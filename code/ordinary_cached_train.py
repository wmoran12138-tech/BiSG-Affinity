"""Complete-model training: shuffle each epoch, use every row exactly once."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import json
import math
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from model import AffinityModel, ModelConfig
from pipeline import (FeatureStore, PairDataset, checked_pairs, training_normalization,
                      evaluate, loader, write_json, write_csv, atomic_save, sha_file, choose_device)
from joint_train import batch
from ranking_objective import canonical_pairs, validation_diagnostics
from training_outputs import training_log, annotate, rng_state, restore_rng
from memory_features import MemoryFeatureStore


def shuffled_batches(rows, size=64):
    indices = list(range(len(rows)))
    random.shuffle(indices)
    for offset in range(0, len(indices), size):
        yield indices[offset:offset+size]


def run(args):
    if args.epochs < 1 or args.patience < 0 or args.micro_batch < 1:
        raise ValueError('epochs/micro_batch must be positive, patience nonnegative')
    out = Path(args.output)
    if not args.resume and (out/'run_config.json').exists():
        raise ValueError('Existing run: use --resume or a new output directory')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    store = MemoryFeatureStore(args.features)
    rows = checked_pairs(args.pairs, store.index, training=True)
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    store.preload(r[k] for r in train + val for k in ('protein_a', 'protein_b'))
    pairs = canonical_pairs(train, store.index)
    val_pairs = canonical_pairs(val, store.index)
    groups = []  # Regression only; no condition or family-based sampling.
    print(f'Train={len(train)} val={len(val)}; test excluded from evaluation. Verified difference groups={len(groups)}', flush=True)
    if not groups:
        print('Difference loss INACTIVE: no verified experimental-condition groups. No source-proxy comparisons used.', flush=True)
    saved = torch.load(out/'last.pt', map_location='cpu', weights_only=True) if args.resume else None
    print('Computing train-only normalization...' if not saved else 'Restoring checkpoint...', flush=True)
    norm = saved['normalization'] if saved else training_normalization(train, store)
    config = ModelConfig(hidden_dim=256, dropout=.2, cnn_layers=3, pair_tokens=0)
    model = AffinityModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=3, min_lr=1e-6)
    source_files = ['ordinary_cached_train.py', 'memory_features.py', 'model.py', 'pipeline.py', 'data.py', 'joint_train.py', 'ranking_objective.py', 'training_outputs.py']
    provenance = dict(arguments=vars(args), pairs_sha256=sha_file(args.pairs),
                      feature_index_sha256=sha_file(Path(args.features)/'index.json'),
                      conditions_sha256=None,
                      sources={p: sha_file(p) for p in source_files})
    settings = dict(sampling='epoch shuffle without replacement; every training row exactly once',
                    feature_cache='CPU RAM, train/val proteins only',
                    cached_proteins=len(store.records), preload_seconds=store.preload_seconds,
                    family_cap=None, batch_size=64, regression='0.5 * standardized MSE',
                    difference_weight=.05 if groups else 0., requested_difference_weight=0.,
                    verified_groups=len(groups), checkpoint_selection='minimum validation MSE',
                    mutation_numbering_audit='Not independently verified against original experimental constructs')
    history, best, best_epoch, stale, start = [], float('inf'), 0, 0, 1
    if saved:
        for key in ('pairs_sha256', 'feature_index_sha256', 'conditions_sha256', 'sources'):
            if saved['provenance'][key] != provenance[key]:
                raise ValueError(f'Resume mismatch: {key}')
        for key in ('seed', 'micro_batch', 'patience'):
            if saved['provenance']['arguments'][key] != vars(args)[key]:
                raise ValueError(f'Resume argument mismatch: {key}')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); restore_rng(saved['rng'])
        history, best, best_epoch, stale, start = saved['history'], saved['best_val_mse'], saved['best_epoch'], saved['stale'], saved['epoch']+1
    else:
        snapshot = out/'source_snapshot'; snapshot.mkdir(parents=True, exist_ok=True)
        for p in source_files:
            shutil.copy2(p, snapshot/p)
        write_json(out/'run_config.json', dict(model=asdict(config), normalization=norm, settings=settings, **provenance))
    dataset = PairDataset(train, store, norm['neighbor_mean'], norm['neighbor_std'])
    def checkpoint(epoch):
        return dict(model_config=asdict(config), state_dict=model.state_dict(), normalization=norm,
                    feature_settings=store.index['settings'], provenance=provenance, epoch=epoch,
                    best_val_mse=best, best_val_rmse=math.sqrt(best), settings=settings)
    write_json(out/'run_summary.json', dict(status='running', completed_epochs=start-1, settings=settings))
    for epoch in range(start, args.epochs+1):
        if args.patience > 0 and stale >= args.patience:
            break
        model.train(); counts = Counter(); family_counts = Counter(); mse_sum = 0.; diff_sum = 0.; n_groups = 0
        tick = time.perf_counter(); lr = optimizer.param_groups[0]['lr']
        for step, indices in enumerate(shuffled_batches(train), 1):
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(indices), args.micro_batch):
                members = indices[offset:offset+args.micro_batch]
                a, b, y, ids = batch(dataset, members, device)
                pred = model(a, b); target = (y-norm['target_mean'])/norm['target_std']
                errors = (pred-target).square()
                loss = .5*errors.sum()/len(indices)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite regression loss')
                loss.backward(); mse_sum += errors.detach().sum().item(); counts.update(ids)
                family_counts.update(train[i]['group_id'] for i in members)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 5 == 0:
                print(f'Epoch {epoch}/{args.epochs} step {step}/{math.ceil(len(train)/64)} MSE_z={mse_sum/sum(counts.values()):.5f} lr={lr:.2g} unique={len(counts)} diff_groups={n_groups}', flush=True)
        assert len(counts) == len(train) and set(counts.values()) == {1}, 'Epoch coverage violated'
        predictions, scores = evaluate(model, loader(val, store, norm, args.micro_batch), device, norm)
        scores.update(validation_diagnostics(predictions, val_pairs)); predictions = annotate(predictions, val)
        if not math.isfinite(scores['mse']):
            raise RuntimeError('Nonfinite validation MSE')
        scheduler.step(scores['mse'])
        history.append(dict(epoch=epoch, train_mse_z=mse_sum/sum(counts.values()), train_difference=diff_sum/max(n_groups,1),
                            unique_training_samples=len(counts), unique_families=len(family_counts), lr=lr,
                            epoch_seconds=time.perf_counter()-tick, **{'val_'+k:v for k,v in scores.items()}))
        if scores['mse'] < best:
            best, best_epoch, stale = scores['mse'], epoch, 0
            atomic_save(checkpoint(epoch), out/'best.pt'); write_csv(out/'val_predictions_best.csv', predictions)
        else:
            stale += 1
        write_csv(out/'history.csv', history); write_csv(out/'val_predictions_latest.csv', predictions)
        write_json(out/'sampling_latest.json', dict(epoch=epoch, sample_counts=dict(counts), family_counts=dict(family_counts)))
        atomic_save(dict(**checkpoint(epoch), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=rng_state(), history=history, best_epoch=best_epoch, stale=stale), out/'last.pt')
        write_json(out/'run_summary.json', dict(status='running', completed_epochs=epoch, best_epoch=best_epoch,
                   best_val_mse=best, latest_validation=scores, settings=settings))
        print(f'Epoch {epoch} val_MSE={scores["mse"]:.5f} fixed_Spearman={scores["fixed_spearman"]} high_Bias={scores["high_bias"]} best={best:.5f}@{best_epoch} stale={stale}/{args.patience}', flush=True)
    summary = json.loads((out/'run_summary.json').read_text())
    summary['status'] = 'early_stopping' if args.patience > 0 and stale >= args.patience else 'max_epochs'
    write_json(out/'run_summary.json', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', required=True)
    p.add_argument('--features', default='features_cache/single_chain')
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=0, help='0 disables early stopping')
    p.add_argument('--micro-batch', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    with training_log(args.output):
        try:
            run(args)
        except BaseException as error:
            path = Path(args.output)/'run_summary.json'
            summary = json.loads(path.read_text()) if path.exists() else {}
            summary.update(status='failed', error=str(error)); write_json(path, summary)
            raise
