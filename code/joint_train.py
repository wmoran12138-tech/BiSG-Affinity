"""Joint partner-interaction fine tuning with separate regression/ranking streams."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from model import AffinityModel, ModelConfig
from pipeline import (FeatureStore, PairDataset, pair_collate, to_device, checked_pairs,
                      evaluate, loader, write_json, write_csv, atomic_save, sha_file, choose_device)
from ranking_objective import canonical_pairs, validation_diagnostics
from training_outputs import annotate, rng_state, restore_rng, training_log


class AnchorSampler:
    def __init__(self, rows, pairs, gap):
        self.rows, self.pairs, self.gap = rows, pairs, gap
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            for anchor in set(pairs[row['sample_id']]):
                groups[anchor].append(i)
        self.groups, self.comparisons = {}, {}
        for anchor, indices in groups.items():
            valid = [(i, j) for i, j in combinations(indices, 2)
                     if pairs[rows[i]['sample_id']] != pairs[rows[j]['sample_id']]
                     and abs(rows[i]['target_pkd'] - rows[j]['target_pkd']) >= gap
                     and rows[i]['target_pkd'] != rows[j]['target_pkd']]
            if valid:
                self.groups[anchor], self.comparisons[anchor] = indices, valid
        self.anchors = sorted(self.groups)

    def sample(self, count=8, partners=4):
        result = []
        for anchor in random.sample(self.anchors, min(count, len(self.anchors))):
            indices = list(random.choice(self.comparisons[anchor]))
            seen = {self.pairs[self.rows[i]['sample_id']] for i in indices}
            rest = self.groups[anchor].copy()
            random.shuffle(rest)
            for i in rest:
                key = self.pairs[self.rows[i]['sample_id']]
                if len(indices) >= partners:
                    break
                if key not in seen:
                    seen.add(key)
                    indices.append(i)
            result.append((anchor, indices))
        return result


def anchor_loss(prediction, raw_y, gap):
    i, j = torch.triu_indices(len(raw_y), len(raw_y), offset=1, device=prediction.device)
    delta = raw_y[i] - raw_y[j]
    valid = (delta.abs() >= gap) & (delta != 0)
    terms = torch.nn.functional.softplus(-delta[valid].sign() * (prediction[i[valid]]-prediction[j[valid]]))
    return (terms.mean() if terms.numel() else prediction.sum()*0.), int(valid.sum())


def phase(model, frozen):
    model.train()
    for module in (model.encoder, model.head):
        module.requires_grad_(not frozen)
        if frozen:
            module.eval()


def label_audit(rows, pairs):
    groups = defaultdict(list)
    for row in rows:
        groups[pairs[row['sample_id']]].append(row)
    conflicts = []
    for key, members in groups.items():
        values = [r['target_pkd'] for r in members]
        if max(values)-min(values) >= 0.5:
            conflicts.append(dict(pair=list(key), ids=[r['sample_id'] for r in members], pkd=values))
    ys = [r['target_pkd'] for r in rows]
    return dict(n=len(rows), high_n=sum(y >= 10 for y in ys), min=min(ys), max=max(ys),
                duplicate_conflicts=conflicts,
                extreme_records=[dict(sample_id=r['sample_id'], pkd=r['target_pkd'])
                                 for r in rows if r['target_pkd'] < 0 or r['target_pkd'] > 16],
                label_types=dict(Counter(r.get('label_type', 'pKd') for r in rows)),
                source_conditions='Original experimental conditions unavailable; no records removed.')


def batch(dataset, indices, device):
    a, b, y, ids = pair_collate([dataset[i] for i in indices])
    return to_device(a, device), to_device(b, device), y.to(device), ids


def run(args):
    output = Path(args.output)
    if not args.resume and any((output/n).exists() for n in ('best.pt', 'last.pt', 'run_config.json')):
        raise ValueError('Use a new output directory')
    if min(args.epochs, args.batch_size, args.micro_batch, args.anchors, args.patience) < 1:
        raise ValueError('Counts must be positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    store = FeatureStore(args.features)
    rows = checked_pairs(args.pairs, store.index, training=True)
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    train_pairs, val_pairs = canonical_pairs(train, store.index), canonical_pairs(val, store.index)
    source = torch.load(args.initialize, map_location='cpu', weights_only=True)
    for key, value in [('pairs_sha256', sha_file(args.pairs)),
                       ('feature_index_sha256', sha_file(Path(args.features)/'index.json'))]:
        if source['provenance'][key] != value:
            raise ValueError(f'Initialization data mismatch: {key}')
    if source['feature_settings'] != store.index['settings']:
        raise ValueError('Initialization feature settings differ')
    config = ModelConfig(**source['model_config'])
    if config.pair_tokens:
        raise ValueError('Initialize from an original global model')
    config.pair_tokens, config.pair_dim = 32, 128
    normalization = source['normalization']
    model = AffinityModel(config).to(device)
    incompatible = model.load_state_dict(source['state_dict'], strict=False)
    if incompatible.unexpected_keys or any(not k.startswith('pair_correction.') for k in incompatible.missing_keys):
        raise ValueError('Unexpected initialization key mismatch')
    optimizer = torch.optim.AdamW([
        dict(params=list(model.encoder.parameters())+list(model.head.parameters()), lr=1e-5),
        dict(params=model.pair_correction.parameters(), lr=1e-4)], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, threshold=0., threshold_mode='abs', min_lr=[1e-7, 1e-6])
    dataset = PairDataset(train, store, normalization['neighbor_mean'], normalization['neighbor_std'])
    sampler = AnchorSampler(train, train_pairs, 0.5)
    if not sampler.anchors:
        raise ValueError('No eligible training anchors')
    weight_mean = sum(1.5 if r['target_pkd'] >= 10 else 1. for r in train)/len(train)
    provenance = dict(arguments=vars(args), pairs_sha256=sha_file(args.pairs),
                      feature_index_sha256=sha_file(Path(args.features)/'index.json'),
                      initialization_sha256=sha_file(args.initialize), features_settings=store.index['settings'])
    settings = dict(freeze_epochs=2, rank_weight=0.05, rank_min_gap=0.5, high_cutoff=10., high_weight=1.5,
                    weight_mean=weight_mean, old_lr=1e-5, new_lr=1e-4, weight_decay=1e-4,
                    partners_per_anchor=4, clip_norm=1., scheduler_min_lr=[1e-7, 1e-6])
    history, best, best_epoch, stale, start, elapsed = [], float('inf'), 0, 0, 1, 0.
    started = time.perf_counter()

    def score():
        predictions, scores = evaluate(model, loader(val, store, normalization, args.micro_batch), device, normalization)
        scores.update(validation_diagnostics(predictions, val_pairs))
        return annotate(predictions, val), scores

    def checkpoint(epoch):
        return dict(model_config=asdict(config), state_dict=model.state_dict(), normalization=normalization,
                    feature_settings=store.index['settings'], epoch=epoch, best_val_mse=best,
                    best_val_rmse=math.sqrt(best), provenance=provenance, joint_settings=settings)

    if args.resume:
        saved = torch.load(output/'last.pt', map_location='cpu', weights_only=True)
        for key in ('pairs_sha256', 'feature_index_sha256', 'initialization_sha256'):
            if saved['provenance'][key] != provenance[key]:
                raise ValueError(f'Resume mismatch: {key}')
        for key, value in vars(args).items():
            if key not in ('resume', 'epochs') and saved['provenance']['arguments'][key] != value:
                raise ValueError(f'Resume must preserve {key}')
        if saved['joint_settings'] != settings or saved['model_config'] != asdict(config):
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history, best, best_epoch, stale = saved['history'], saved['best_val_mse'], saved['best_epoch'], saved['stale']
        start, elapsed = saved['epoch']+1, saved['elapsed_seconds']
        restore_rng(saved['rng'])
    else:
        write_json(output/'label_audit.json', label_audit(train, train_pairs))
        write_json(output/'run_config.json', dict(model=asdict(config), normalization=normalization,
                   joint_settings=settings, eligible_anchors=len(sampler.anchors), **provenance))
        print(f'Initializing from epoch {source["epoch"]}; evaluating epoch 0 baseline...', flush=True)
        predictions, scores = score()
        if 'best_val_mse' in source and abs(scores['mse']-source['best_val_mse']) > 1e-3:
            raise RuntimeError('Epoch 0 does not reproduce initialization validation MSE')
        best = scores['mse']
        write_json(output/'baseline_metrics.json', scores)
        atomic_save(checkpoint(0), output/'best.pt')
        write_csv(output/'val_predictions_best.csv', predictions)
        print(f'Baseline val_MSE={best:.6f}; anchors={len(sampler.anchors)}; high weight=1.5', flush=True)
    print(f'Joint training: micro_batch={args.micro_batch}, logical_batch={args.batch_size}, '
          f'anchors/step={args.anchors}, max_epochs={args.epochs}, patience={args.patience}', flush=True)
    write_json(output/'run_summary.json', dict(status='running', completed_epochs=start-1,
               best_epoch=best_epoch, best_val_mse=best))
    for epoch in range(start, args.epochs+1):
        if stale >= args.patience:
            break
        frozen = epoch <= 2
        phase(model, frozen)
        order = list(range(len(train)))
        random.shuffle(order)
        losses, ranks, mse_sum, steps, comparisons = 0., 0., 0., 0, 0
        sample_counts, anchor_counts = Counter(), Counter()
        tick = time.perf_counter()
        lrs = [g['lr'] for g in optimizer.param_groups]
        for offset in range(0, len(order), args.batch_size):
            indices = order[offset:offset+args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for m in range(0, len(indices), args.micro_batch):
                a, b, y, ids = batch(dataset, indices[m:m+args.micro_batch], device)
                pred = model(a, b)
                target = (y-normalization['target_mean'])/normalization['target_std']
                error = (pred-target).square()
                weights = torch.where(y >= 10, 1.5, 1.)/weight_mean
                loss = 0.5*(weights*error).sum()/len(indices)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite regression loss')
                loss.backward()
                losses += loss.item()*len(indices)
                mse_sum += error.detach().sum().item()
                del a, b, pred, error, loss
            groups = sampler.sample(args.anchors)
            for anchor, members in groups:
                a, b, raw_y, ids = batch(dataset, members, device)
                pred = model(a, b)
                rank, n = anchor_loss(pred, raw_y, 0.5)
                if not torch.isfinite(rank):
                    raise RuntimeError('Non-finite ranking loss')
                (0.05*rank/len(groups)).backward()
                ranks += rank.item()/len(groups)
                comparisons += n
                sample_counts.update(ids)
                anchor_counts[anchor] += 1
                del a, b, pred, rank
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 10 == 0:
                print(f'Epoch {epoch} step {steps}/{math.ceil(len(train)/args.batch_size)} '
                      f'phase={"head_only" if frozen else "joint"} comparisons={comparisons}', flush=True)
        predictions, scores = score()
        if epoch % 5 == 0:
            train_predictions, train_scores = evaluate(
                model, loader(train, store, normalization, args.micro_batch), device, normalization)
            train_scores.update(validation_diagnostics(train_predictions, train_pairs))
            write_json(output/f'train_eval_epoch{epoch}.json', train_scores)
        scheduler.step(scores['mse'])
        row = dict(epoch=epoch, phase='head_only' if frozen else 'joint',
                   train_regression=losses/len(train), train_mse_z=mse_sum/len(train), train_rank=ranks/steps,
                   rank_comparisons=comparisons, rank_covered_samples=len(sample_counts),
                   rank_coverage=len(sample_counts)/len(train), rank_anchors=len(anchor_counts),
                   old_lr=lrs[0], new_lr=lrs[1], epoch_seconds=time.perf_counter()-tick,
                   **{'val_'+k: v for k, v in scores.items()})
        history.append(row)
        if scores['mse'] < best:
            best, best_epoch, stale = scores['mse'], epoch, 0
            atomic_save(checkpoint(epoch), output/'best.pt')
            write_csv(output/'val_predictions_best.csv', predictions)
        else:
            stale += 1
        write_csv(output/'history.csv', history)
        write_csv(output/'val_predictions_latest.csv', predictions)
        write_json(output/'sampling_latest.json', dict(epoch=epoch, sample_counts=dict(sample_counts),
                                                       anchor_counts=dict(anchor_counts)))
        atomic_save(dict(**checkpoint(epoch), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         history=history, best_epoch=best_epoch, stale=stale, rng=rng_state(),
                         elapsed_seconds=elapsed+time.perf_counter()-started), output/'last.pt')
        write_json(output/'run_summary.json', dict(status='running', completed_epochs=epoch, best_epoch=best_epoch,
                   best_val_mse=best, latest_validation=scores, elapsed_seconds=elapsed+time.perf_counter()-started))
        print(f'Epoch {epoch}: val_MSE={scores["mse"]:.5f} high_Bias={scores["high_bias"]} '
              f'fixed_Spearman={scores["fixed_spearman"]} best={best:.5f}@{best_epoch} stale={stale}', flush=True)
    best_saved = torch.load(output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best_saved['state_dict'])
    predictions, scores = score()
    write_csv(output/'val_predictions.csv', predictions)
    write_json(output/'metrics.json', {'val': scores})
    write_json(output/'run_summary.json', dict(status='early_stopping' if stale >= args.patience else 'max_epochs',
               completed_epochs=history[-1]['epoch'] if history else 0, best_epoch=best_epoch, best_val_mse=best,
               validation=scores, elapsed_seconds=elapsed+time.perf_counter()-started))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initialize', default='runs/cnn3_h256_mse_rank005_bs64_drop02_plateau_seed42/best.pt')
    p.add_argument('--pairs', default='datasets/single_chain/pairs_ppi_homology90_7-1-2_seed42.csv')
    p.add_argument('--features', default='features_cache/single_chain')
    p.add_argument('--output', default='runs/joint_pair_h256_seed42')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--micro-batch', type=int, default=8)
    p.add_argument('--anchors', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--resume', action='store_true')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    with training_log(args.output):
        try:
            run(args)
        except BaseException as error:
            path = Path(args.output)/'run_summary.json'
            summary = json.loads(path.read_text()) if path.exists() else {}
            summary.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            write_json(path, summary)
            raise
