"""CLI: prepare sequence/PDB inputs, train affinity model, evaluate, predict."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset

from data import collate_proteins, to_device
from features import ESMExtractor, SCHEMA, sequence_text, sha_file, structure_features
from model import AffinityModel, ModelConfig
from training_outputs import training_log, rng_state, restore_rng, annotate, experiments
from ranking_objective import canonical_pairs, same_protein_ranking, validation_diagnostics


def read_csv(path, required):
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: required columns are {required}')
        rows = [{k: (v or '').strip() for k, v in row.items()} for row in reader]
    if not rows:
        raise ValueError(f'{path}: empty table')
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def choose_device(name):
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


def resolve_input(base, value):
    path = Path(value)
    return path if path.is_absolute() else base / path


def prepare(args):
    rows = read_csv(args.proteins, ['protein_id', 'sequence', 'pdb'])
    base = Path(args.proteins).resolve().parent
    output = Path(args.features)
    output.mkdir(parents=True, exist_ok=True)
    ids = [r['protein_id'] for r in rows]
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('protein_id must be nonempty and unique (use pair-specific IDs for multimer chains)')
    device = choose_device(args.device)
    extractor = None
    needs_esm = any(not row.get('esm') for row in rows)
    if needs_esm and not args.esm_weights:
        raise ValueError('--esm-weights is required unless every row supplies an esm feature file')
    weights_hash = sha_file(args.esm_weights) if needs_esm else None
    settings = dict(schema=SCHEMA, geometry_dim=21, esm_dim=1280, radius=args.radius,
                    dssp_accessibility='Sander', structure_scope='isolated_chain',
                    esm_model='esm2_t33_650M_UR50D', esm_layer=33,
                    esm_window=args.esm_window, esm_overlap=args.esm_overlap)
    index = dict(settings=settings, proteins={})
    sequence_cache = output / 'esm_cache'
    sequence_cache.mkdir(exist_ok=True)
    for number, row in enumerate(rows, 1):
        sequence = sequence_text(row['sequence'])
        pdb = resolve_input(base, row['pdb'])
        esm_path = resolve_input(base, row['esm']) if row.get('esm') else None
        fingerprint = dict(sequence=sequence, pdb_sha256=sha_file(pdb),
                           chain=row.get('chain', ''), settings=settings,
                           esm_source_sha256=sha_file(esm_path) if esm_path else weights_hash)
        signature = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        filename = signature + '.pt'
        destination = output / filename
        if not destination.exists():
            structure = structure_features(pdb, sequence, row.get('chain', ''), args.radius, args.dssp)
            if esm_path:
                stored = torch.load(esm_path, map_location='cpu', weights_only=True)
                if not isinstance(stored, dict) or stored.get('sequence') != sequence:
                    raise ValueError(f'{esm_path}: precomputed features must include matching sequence')
                if stored.get('model') != settings['esm_model'] or stored.get('layer') != 33:
                    raise ValueError(f'{esm_path}: expected model and layer metadata')
                embedding = stored.get('embedding', stored.get('esm'))
                if embedding is None:
                    raise ValueError(f'{esm_path}: missing embedding field')
            else:
                cache_key = hashlib.sha256(json.dumps([sequence, weights_hash, args.esm_window,
                                                       args.esm_overlap]).encode()).hexdigest()
                cached = sequence_cache / (cache_key + '.pt')
                if cached.exists():
                    embedding = torch.load(cached, map_location='cpu', weights_only=True)
                else:
                    if extractor is None:
                        print('Loading local ESM2 weights...', flush=True)
                        extractor = ESMExtractor(args.esm_weights, device, args.esm_window, args.esm_overlap)
                    embedding = extractor(sequence)
                    atomic_save(embedding, cached)
            embedding = torch.as_tensor(embedding, dtype=torch.float32).cpu().contiguous()
            if embedding.shape != (len(sequence), 1280) or not torch.isfinite(embedding).all():
                raise ValueError(f'{row["protein_id"]}: invalid ESM2 shape/values')
            record = dict(sequence=sequence, esm=embedding, **structure,
                          fingerprint=fingerprint)
            collate_proteins([record])  # Validate before accepting a cache file.
            atomic_save(record, destination)
        index['proteins'][row['protein_id']] = dict(file=filename, length=len(sequence),
            sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest())
        print(f'Prepared {number}/{len(rows)}: {row["protein_id"]} L={len(sequence)}', flush=True)
    write_json(output / 'index.json', index)
    print(f'Feature index: {output / "index.json"}', flush=True)


def label_pkd(row):
    value = float(row['label'])
    if not math.isfinite(value):
        raise ValueError('Labels must be finite')
    kind = row.get('label_type', 'pKd') or 'pKd'
    if kind.lower() == 'pkd':
        return value
    if kind.lower() == 'kd':
        factors = {'M': 1., 'mM': 1e-3, 'uM': 1e-6, 'µM': 1e-6, 'nM': 1e-9, 'pM': 1e-12}
        unit = row.get('unit', '')
        if unit not in factors or value <= 0:
            raise ValueError('Kd must be positive and use explicit M/mM/uM/nM/pM units')
        return -math.log10(value) - math.log10(factors[unit])
    raise ValueError('This pipeline supports absolute pKd or Kd, not delta-delta-G or other labels')


def checked_pairs(path, index, training=False):
    rows = read_csv(path, ['sample_id', 'protein_a', 'protein_b'] + (['label', 'split'] if training else []))
    ids, assignments, groups = set(), {}, {}
    for row in rows:
        if not row['sample_id'] or row['sample_id'] in ids:
            raise ValueError('sample_id must be nonempty and unique')
        ids.add(row['sample_id'])
        for key in ['protein_a', 'protein_b']:
            if row[key] not in index['proteins']:
                raise ValueError(f'Missing prepared protein: {row[key]}')
        if row.get('label'):
            row['target_pkd'] = label_pkd(row)
        elif training:
            raise ValueError('Training rows require labels')
        if training:
            split = row['split']
            if split not in {'train', 'val', 'test'}:
                raise ValueError('split must be train, val or test')
            key = tuple(sorted(index['proteins'][row[k]]['sequence_sha256'] for k in ['protein_a','protein_b']))
            if key in assignments and assignments[key] != split:
                raise ValueError('Same sequence pair (including A/B swap) occurs across splits')
            assignments[key] = split
            if row.get('group_id'):
                group = row['group_id']
                if group in groups and groups[group] != split:
                    raise ValueError(f'group_id {group} occurs across splits')
                groups[group] = split
    if training and not {'train', 'val'}.issubset({r['split'] for r in rows}):
        raise ValueError('Explicit train and val rows are required; no automatic random split')
    return rows


class FeatureStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.index = json.loads((self.folder / 'index.json').read_text())
        if self.index['settings']['schema'] != SCHEMA:
            raise ValueError('Unsupported feature schema')

    @lru_cache(maxsize=32)
    def get(self, protein_id):
        path = self.folder / self.index['proteins'][protein_id]['file']
        return torch.load(path, map_location='cpu', weights_only=True)


class PairDataset(Dataset):
    def __init__(self, rows, store, neighbor_mean, neighbor_std):
        self.rows, self.store = rows, store
        self.mean, self.std = neighbor_mean, neighbor_std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        proteins = []
        for key in ['protein_a', 'protein_b']:
            record = dict(self.store.get(row[key]))
            geometry = record['geometry'].clone()
            valid = record['structure_mask']
            geometry[valid, 18] = (geometry[valid, 18] - self.mean) / self.std
            record['geometry'] = geometry
            proteins.append(record)
        return proteins[0], proteins[1], row.get('target_pkd', float('nan')), row['sample_id']


def pair_collate(items):
    a, b, y, ids = zip(*items)
    return collate_proteins(a), collate_proteins(b), torch.tensor(y, dtype=torch.float32), ids


def loader(rows, store, normalization, batch_size, shuffle=False):
    return DataLoader(PairDataset(rows, store, normalization['neighbor_mean'], normalization['neighbor_std']),
                      batch_size=batch_size, shuffle=shuffle, collate_fn=pair_collate, num_workers=0)


def training_normalization(rows, store):
    values = np.array([r['target_pkd'] for r in rows], dtype=float)
    ids = set(r[k] for r in rows for k in ['protein_a', 'protein_b'])
    total = squares = 0.
    count = 0
    for protein_id in sorted(ids):
        record = store.get(protein_id)
        x = record['geometry'][record['structure_mask'], 18].double()
        total += x.sum().item()
        squares += (x*x).sum().item()
        count += x.numel()
    mean = total / max(count, 1)
    target_std = float(values.std())
    neighbor_std = math.sqrt(max(0., squares/max(count,1)-mean*mean))
    return dict(target_mean=float(values.mean()), target_std=target_std if target_std > 1e-6 else 1.,
                neighbor_mean=mean, neighbor_std=neighbor_std if neighbor_std > 1e-6 else 1.)


def concordance_index(target, prediction):
    """Uncensored pKd CI: exclude tied targets; tied predictions score 0.5.

    Higher predicted pKd must agree with higher observed pKd. O(n^2) time,
    O(n) temporary memory; suitable for these validation/test set sizes.
    """
    target, prediction = np.asarray(target), np.asarray(prediction)
    concordant, comparable = 0., 0
    for i in range(len(target)-1):
        delta_y = target[i+1:] - target[i]
        delta_p = prediction[i+1:] - prediction[i]
        valid = delta_y != 0
        comparable += int(valid.sum())
        concordant += np.count_nonzero((np.sign(delta_y) == np.sign(delta_p)) & valid)
        concordant += 0.5 * np.count_nonzero((delta_p == 0) & valid)
    return float(concordant/comparable) if comparable else None


def metrics(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    valid = np.isfinite(target) & np.isfinite(prediction)
    target, prediction = target[valid], prediction[valid]
    if not len(target):
        return dict(n=0, mse=None, rmse=None, mae=None, pearson=None, spearman=None, ci=None,
                    r2=None, bias=None, within_0_5_pct=None, within_1_0_pct=None)
    error = prediction-target
    squared_error = np.mean(error**2)
    target_variance = np.mean((target-target.mean())**2)
    result = dict(n=len(target), mse=float(squared_error), rmse=float(np.sqrt(squared_error)),
                  mae=float(np.mean(abs(error))), pearson=None, spearman=None,
                  ci=concordance_index(target, prediction),
                  r2=float(1-squared_error/target_variance) if target_variance > 0 else None,
                  bias=float(np.mean(error)),
                  within_0_5_pct=float(100*np.mean(abs(error) <= 0.5)),
                  within_1_0_pct=float(100*np.mean(abs(error) <= 1.0)))
    if len(target) >= 2 and np.ptp(target) > 0 and np.ptp(prediction) > 0:
        result.update(pearson=float(pearsonr(target, prediction).statistic),
                      spearman=float(spearmanr(target, prediction).statistic))
    return result


def metric_text(value, decimals=4):
    return 'N/A' if value is None else f'{value:.{decimals}f}'


def print_metrics(label, scores):
    """Show the complete labeled evaluation once, with explicit units."""
    if not scores['n']:
        return
    print(f'{label} (n={scores["n"]}): MSE={metric_text(scores["mse"])} pKd^2 '
          f'RMSE={metric_text(scores["rmse"])} pKd '
          f'MAE={metric_text(scores["mae"])} pKd R2={metric_text(scores["r2"])} '
          f'Bias={metric_text(scores["bias"])} pKd Pearson={metric_text(scores["pearson"])} '
          f'Spearman={metric_text(scores["spearman"])} CI={metric_text(scores["ci"])} '
          f'|error|<=0.5: {metric_text(scores["within_0_5_pct"], 1)}% '
          f'|error|<=1.0: {metric_text(scores["within_1_0_pct"], 1)}%', flush=True)


@torch.inference_mode()
def evaluate(model, batches, device, normalization):
    model.eval()
    rows, targets, predictions = [], [], []
    loss_sum, labeled_count = 0., 0
    for a, b, y, ids in batches:
        output = model(to_device(a, device), to_device(b, device))
        output = output.cpu()
        valid = torch.isfinite(y)
        if valid.any():
            normalized_y = (y[valid]-normalization['target_mean'])/normalization['target_std']
            loss_sum += torch.nn.functional.huber_loss(output[valid], normalized_y, reduction='sum').item()
            labeled_count += int(valid.sum())
        output = output * normalization['target_std'] + normalization['target_mean']
        if not torch.isfinite(output).all():
            raise RuntimeError('Non-finite prediction')
        for sample_id, target, prediction in zip(ids, y.tolist(), output.tolist()):
            rows.append(dict(sample_id=sample_id, true_pKd=target if math.isfinite(target) else '',
                             predicted_pKd=prediction))
            targets.append(target)
            predictions.append(prediction)
    scores = metrics(targets, predictions)
    scores['huber'] = loss_sum/labeled_count if labeled_count else None
    return rows, scores


def train(args):
    with training_log(args.output):
        try:
            return train_impl(args)
        except BaseException as error:
            summary_path = Path(args.output)/'run_summary.json'
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                if summary.get('stop_reason') == 'running':
                    summary['stop_reason'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
                    summary['error'] = str(error)
                    write_json(summary_path, summary)
            raise


def train_impl(args):
    started = time.perf_counter()
    loss_defaults = dict(regression_loss='huber', rank_weight=0., rank_min_gap=0.5)
    for key, default in loss_defaults.items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if args.regression_loss not in ('huber', 'mse'):
        raise ValueError('Unsupported regression-loss')
    if any(not math.isfinite(v) or v < 0 for v in (args.rank_weight, args.rank_min_gap)):
        raise ValueError('rank-weight and rank-min-gap must be finite and nonnegative')
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 0:
        raise ValueError('epochs and batch-size must be positive; patience must be nonnegative (0 disables early stopping)')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('lr must be positive and weight-decay nonnegative and finite')
    if not 0 <= args.dropout < 1:
        raise ValueError('dropout must be in [0, 1)')
    if args.lr_patience < 0:
        raise ValueError('lr-patience must be nonnegative')
    if not math.isfinite(args.lr_factor) or not 0 < args.lr_factor < 1:
        raise ValueError('lr-factor must be finite and between 0 and 1')
    if not math.isfinite(args.min_lr) or args.min_lr < 0:
        raise ValueError('min-lr must be finite and nonnegative')
    if args.lr_scheduler == 'plateau' and args.min_lr > args.lr:
        raise ValueError('min-lr must not exceed the initial lr')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    store = FeatureStore(args.features)
    rows = checked_pairs(args.pairs, store.index, training=True)
    partitions = {s: [r for r in rows if r['split'] == s] for s in ['train','val','test']}
    train_pairs = canonical_pairs(partitions['train'], store.index)
    train_targets = {r['sample_id']: r['target_pkd'] for r in partitions['train']}
    val_pairs = canonical_pairs(partitions['val'], store.index)
    normalization = training_normalization(partitions['train'], store)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output/name).exists() for name in ['best.pt','last.pt','history.csv']):
        raise ValueError('Output already contains best.pt; choose a fresh output directory')
    config = ModelConfig(hidden_dim=args.hidden_dim, dropout=args.dropout)
    model = AffinityModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience,
        threshold=0., threshold_mode='abs', min_lr=args.min_lr)
        if args.lr_scheduler == 'plateau' else None)
    train_batches = loader(partitions['train'], store, normalization, args.batch_size, True)
    val_batches = loader(partitions['val'], store, normalization, args.batch_size)
    best, stale, history = float('inf'), 0, []
    provenance = dict(features_settings=store.index['settings'], pairs_sha256=sha_file(args.pairs),
                      feature_index_sha256=sha_file(Path(args.features)/'index.json'), seed=args.seed,
                      torch_version=str(torch.__version__), device=str(device), arguments=vars(args))
    start_epoch, previous_seconds = 1, 0.
    if args.resume:
        resume_path = Path(args.resume).resolve()
        if resume_path != (output/'last.pt').resolve():
            raise ValueError('Resume must use last.pt in the same output directory')
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        if ModelConfig(**saved['model_config']) != config:
            raise ValueError('Resume model architecture differs; start a new run for the three-layer CNN')
        for key in ['pairs_sha256','feature_index_sha256','features_settings']:
            if saved['provenance'][key] != provenance[key]:
                raise ValueError(f'Resume mismatch: {key}')
        for key in ['lr','weight_decay','dropout','hidden_dim','batch_size','seed','device']:
            if saved['provenance']['arguments'][key] != vars(args)[key]:
                raise ValueError(f'Resume must preserve {key}; use a new run for tuning')
        for key, default in loss_defaults.items():
            if saved['provenance']['arguments'].get(key, default) != getattr(args, key):
                raise ValueError(f'Resume must preserve {key}; start a new run for a new objective')
        legacy_scheduler_defaults = dict(lr_scheduler='none', lr_factor=0.5, lr_patience=3, min_lr=1e-6)
        for key, default in legacy_scheduler_defaults.items():
            if saved['provenance']['arguments'].get(key, default) != vars(args)[key]:
                raise ValueError(f'Resume must preserve {key}; old fixed-LR runs require --lr-scheduler none')
        if args.patience != saved['provenance']['arguments']['patience'] and args.patience != 0:
            raise ValueError('Resume must preserve patience or set it to 0 to disable early stopping')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        if scheduler is not None:
            if saved.get('scheduler') is None:
                raise ValueError('Resume checkpoint is missing its learning-rate scheduler state')
            scheduler.load_state_dict(saved['scheduler'])
        normalization = saved['normalization']
        best, stale, history = saved.get('best_val_mse', saved['best_val_rmse']**2), saved['stale'], saved['history']
        for row in history:
            row.setdefault('next_lr', row['lr'])
            # MSE can be recovered exactly from RMSE for an old checkpoint.
            row.setdefault('val_mse', row['val_rmse']**2)
            # Other old metrics need predictions that were not saved per epoch.
            for key in ['ci','r2','bias','within_0_5_pct','within_1_0_pct']:
                row.setdefault('val_'+key, None)
        start_epoch, previous_seconds = saved['epoch']+1, saved['elapsed_seconds']
        if args.epochs < saved['epoch']:
            raise ValueError('epochs is the total target, not additional epochs')
        best_checkpoint = saved['best_checkpoint']
        best_checkpoint.setdefault('best_val_mse', best)
        atomic_save(best_checkpoint, output/'best.pt')
        restore_rng(saved['rng'])
        print(f'Resuming after epoch {saved["epoch"]}; total target={args.epochs}', flush=True)
    # Record exact protein overlap. This audit does not establish homology-disjoint splits.
    protein_sets = {s: set(store.index['proteins'][r[k]]['sequence_sha256']
                   for r in part for k in ['protein_a','protein_b']) for s,part in partitions.items()}
    write_json(output/'split_audit.json', dict(counts={s:len(p) for s,p in partitions.items()},
        exact_sequence_overlap={f'{a}_{b}':len(protein_sets[a]&protein_sets[b])
                                for a,b in [('train','val'),('train','test'),('val','test')]},
        homology_audited=False))
    write_json(output/'run_config.json', dict(model=asdict(config), normalization=normalization, **provenance))
    stopped_early = False
    print(f'Objective: {"0.5*MSE(z)" if args.regression_loss == "mse" else "Huber(z)"} '
          f'+ {args.rank_weight:g}*same-protein rank; min gap={args.rank_min_gap:g} pKd', flush=True)
    if args.patience == 0:
        print(f'Early stopping disabled; target={args.epochs} epochs', flush=True)
    if scheduler is not None:
        print(f'LR scheduler: ReduceLROnPlateau on val_MSE; factor={args.lr_factor:g}, '
              f'patience={args.lr_patience}, min_lr={args.min_lr:g}', flush=True)
    else:
        print(f'Fixed learning rate: {optimizer.param_groups[0]["lr"]:g}', flush=True)
    for epoch in range(start_epoch, args.epochs+1):
        if args.patience > 0 and stale >= args.patience:
            stopped_early = True
            break
        epoch_started = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]['lr']
        model.train()
        loss_total = count = mse_total = huber_total = regression_total = rank_total = 0
        rank_comparisons = rank_active_batches = batch_count = 0
        rank_covered, rank_anchors = set(), set()
        for a, b, y, ids in train_batches:
            a, b = to_device(a, device), to_device(b, device)
            y = (y.to(device)-normalization['target_mean'])/normalization['target_std']
            optimizer.zero_grad(set_to_none=True)
            prediction = model(a,b)
            mse = torch.nn.functional.mse_loss(prediction, y)
            huber = torch.nn.functional.huber_loss(prediction, y)
            regression = 0.5 * mse if args.regression_loss == 'mse' else huber
            rank = prediction.sum() * 0.
            if args.rank_weight > 0:
                rank, rank_stats = same_protein_ranking(
                    prediction, ids, train_pairs, train_targets, args.rank_min_gap)
                rank_comparisons += rank_stats['comparisons']
                rank_active_batches += int(rank_stats['comparisons'] > 0)
                rank_covered.update(rank_stats['covered'])
                rank_anchors.update(rank_stats['anchors'])
            loss = regression + args.rank_weight * rank
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item()*len(y)
            mse_total += mse.item()*len(y)
            huber_total += huber.item()*len(y)
            regression_total += regression.item()*len(y)
            rank_total += rank.item()*len(y)
            batch_count += 1
            count += len(y)
        predictions, scores = evaluate(model, val_batches, device, normalization)
        scores.update(validation_diagnostics(predictions, val_pairs))
        if scheduler is not None:
            scheduler.step(scores['mse'])
        next_lr = optimizer.param_groups[0]['lr']
        history.append(dict(epoch=epoch, train_huber=huber_total/count,
                            train_loss=loss_total/count, train_mse=mse_total/count,
                            train_regression=regression_total/count, train_rank=rank_total/count,
                            rank_comparisons=rank_comparisons, rank_active_batches=rank_active_batches,
                            rank_batches=batch_count, rank_covered_samples=len(rank_covered),
                            rank_coverage=len(rank_covered)/count, rank_anchors=len(rank_anchors),
                            lr=epoch_lr, next_lr=next_lr,
                            epoch_seconds=time.perf_counter()-epoch_started, **{f'val_{k}':v for k,v in scores.items()}))
        print(f'Epoch {epoch}: train_loss={loss_total/count:.6f} train_MSE_z={mse_total/count:.6f} '
              f'train_rank={rank_total/count:.6f} '
              f'val_MSE={scores["mse"]:.4f} val_RMSE={scores["rmse"]:.4f} '
              f'val_MAE={scores["mae"]:.4f} '
              f'val_CI={metric_text(scores["ci"])} lr={epoch_lr:.6g} next_lr={next_lr:.6g}', flush=True)
        print(f'  High-pKd: n={scores["high_n"]} MSE={metric_text(scores["high_mse"])} '
              f'Bias={metric_text(scores["high_bias"])}; fixed-protein Spearman='
              f'{metric_text(scores["fixed_spearman"])} '
              f'({scores["fixed_rankable_anchors"]}/{scores["fixed_eligible_anchors"]} anchors); '
              f'rank comparisons={rank_comparisons}, coverage={len(rank_covered)}/{count}', flush=True)
        if next_lr < epoch_lr:
            print(f'  Reduced learning rate: {epoch_lr:.6g} -> {next_lr:.6g} (used from next epoch)', flush=True)
        # Legacy resumed histories lack newly added diagnostics.
        history_keys = list(dict.fromkeys(key for row in history for key in row))
        history = [{key: row.get(key) for key in history_keys} for row in history]
        write_csv(output/'history.csv', history)
        write_csv(output/'val_predictions_latest.csv', annotate(predictions, partitions['val']))
        if scores['mse'] < best:
            best, stale = scores['mse'], 0
            atomic_save(dict(model_config=asdict(config), state_dict=model.state_dict(),
                        normalization=normalization, feature_settings=store.index['settings'],
                        epoch=epoch, best_val_mse=best, best_val_rmse=scores['rmse'],
                        provenance=provenance), output/'best.pt')
            print(f'  Saved best.pt: epoch={epoch} val_MSE={best:.4f}', flush=True)
            write_csv(output/'val_predictions_best.csv', predictions)
        else:
            stale += 1
        atomic_save(dict(model_config=asdict(config), state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler is not None else None,
            normalization=normalization, feature_settings=store.index['settings'], epoch=epoch,
            best_val_mse=best, best_val_rmse=math.sqrt(best), stale=stale, history=history,
            rng=rng_state(), provenance=provenance,
            best_checkpoint=torch.load(output/'best.pt', map_location='cpu', weights_only=True),
            elapsed_seconds=previous_seconds+time.perf_counter()-started), output/'last.pt')
        write_json(output/'run_summary.json', dict(arguments=vars(args), best_epoch=torch.load(
            output/'best.pt', map_location='cpu', weights_only=True)['epoch'], completed_epochs=epoch,
            stop_reason='running', elapsed_seconds=previous_seconds+time.perf_counter()-started,
            validation={key[4:]: value for key, value in
                        min(history, key=lambda row: row['val_mse']).items() if key.startswith('val_')}))
    checkpoint = torch.load(output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    report = {}
    for split in ['val']:
        if partitions[split]:
            predictions, report[split] = evaluate(model, loader(partitions[split], store, normalization,
                                                  args.batch_size), device, normalization)
            report[split].update(validation_diagnostics(predictions, val_pairs))
            write_csv(output/f'{split}_predictions.csv', annotate(predictions, partitions[split]))
    write_json(output/'metrics.json', report)
    write_json(output/'run_summary.json', dict(arguments=vars(args), best_epoch=checkpoint['epoch'],
        completed_epochs=history[-1]['epoch'], stop_reason='early_stopping' if stopped_early else 'max_epochs',
        elapsed_seconds=previous_seconds+time.perf_counter()-started, validation=report['val']))
    experiments(output.parent, write_csv)
    print_metrics('Best validation', report['val'])
    print(f'Best checkpoint: {output / "best.pt"}', flush=True)


def predict(args):
    device = choose_device(args.device)
    store = FeatureStore(args.features)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint['feature_settings'] != store.index['settings']:
        raise ValueError('Prediction feature settings differ from checkpoint')
    model = AffinityModel(ModelConfig(**checkpoint['model_config'])).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    rows = checked_pairs(args.pairs, store.index)
    predictions, scores = evaluate(model, loader(rows, store, checkpoint['normalization'], args.batch_size),
                                    device, checkpoint['normalization'])
    annotate(predictions, rows)
    write_csv(args.output, predictions)
    write_json(str(args.output)+'.metrics.json', scores)
    print_metrics('Labeled predictions', scores)
    print(f'Predictions: {args.output}', flush=True)


def test(args):
    """Explicit held-out evaluation after hyperparameter selection."""
    device = choose_device(args.device)
    store = FeatureStore(args.features)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint['feature_settings'] != store.index['settings']:
        raise ValueError('Test feature settings differ from checkpoint')
    if checkpoint['provenance']['pairs_sha256'] != sha_file(args.pairs):
        raise ValueError('Test must use the same pair manifest as training')
    if checkpoint['provenance']['feature_index_sha256'] != sha_file(Path(args.features)/'index.json'):
        raise ValueError('Test feature index differs from training')
    rows = checked_pairs(args.pairs, store.index, training=True)
    rows = [r for r in rows if r['split'] == 'test']
    if not rows:
        raise ValueError('No held-out test rows')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Test output must be a new or empty directory')
    model = AffinityModel(ModelConfig(**checkpoint['model_config'])).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    predictions, scores = evaluate(model, loader(rows, store, checkpoint['normalization'], args.batch_size),
                                   device, checkpoint['normalization'])
    write_csv(output/'test_predictions.csv', annotate(predictions, rows))
    write_json(output/'metrics.json', {'test': scores})
    write_json(output/'test_config.json', dict(checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha_file(args.checkpoint), pairs_sha256=sha_file(args.pairs), arguments=vars(args)))
    print_metrics('Held-out test', scores)
    print(f'Test results: {output}', flush=True)


def run_all(args):
    prepare(args)
    train(args)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Sequence + PDB -> aligned ESM2/geometric graph features')
    prep.add_argument('--proteins', required=True)
    prep.add_argument('--features', required=True)
    prep.add_argument('--esm-weights')
    prep.add_argument('--esm-window', type=int, default=1022)
    prep.add_argument('--esm-overlap', type=int, default=128)
    prep.add_argument('--radius', type=float, default=10.)
    prep.add_argument('--dssp', default='mkdssp')
    training = commands.add_parser('train', help='Train and select on validation only')
    training.add_argument('--pairs', required=True)
    training.add_argument('--features', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--patience', type=int, default=0, help='Early stopping patience; 0 disables it (default)')
    training.add_argument('--batch-size', type=int, default=8)
    training.add_argument('--lr', type=float, default=1e-4)
    training.add_argument('--hidden-dim', type=int, default=256)
    training.add_argument('--seed', type=int, default=42)
    inference = commands.add_parser('predict', help='Load trained checkpoint and predict new pairs')
    inference.add_argument('--pairs', required=True)
    inference.add_argument('--features', required=True)
    inference.add_argument('--checkpoint', required=True)
    inference.add_argument('--output', required=True)
    inference.add_argument('--batch-size', type=int, default=2)
    testing = commands.add_parser('test', help='Explicit final held-out test evaluation')
    testing.add_argument('--pairs', required=True)
    testing.add_argument('--features', required=True)
    testing.add_argument('--checkpoint', required=True)
    testing.add_argument('--output', required=True)
    testing.add_argument('--batch-size', type=int, default=2)
    complete = commands.add_parser('all', help='Prepare then train with validation only; no test evaluation')
    complete.add_argument('--proteins', required=True)
    complete.add_argument('--pairs', required=True)
    complete.add_argument('--features', required=True)
    complete.add_argument('--output', required=True)
    complete.add_argument('--esm-weights')
    complete.add_argument('--esm-window', type=int, default=1022)
    complete.add_argument('--esm-overlap', type=int, default=128)
    complete.add_argument('--radius', type=float, default=10.)
    complete.add_argument('--dssp', default='mkdssp')
    complete.add_argument('--epochs', type=int, default=100)
    complete.add_argument('--patience', type=int, default=0, help='Early stopping patience; 0 disables it (default)')
    complete.add_argument('--batch-size', type=int, default=8)
    complete.add_argument('--lr', type=float, default=1e-4)
    complete.add_argument('--hidden-dim', type=int, default=256)
    complete.add_argument('--seed', type=int, default=42)
    for command in [training, complete]:
        command.add_argument('--regression-loss', choices=['huber', 'mse'], default='huber',
                             help='mse uses 0.5*MSE on train-standardized pKd')
        command.add_argument('--rank-weight', type=float, default=0.)
        command.add_argument('--rank-min-gap', type=float, default=0.5,
                             help='Minimum observed difference in ORIGINAL pKd for ranking')
        command.add_argument('--resume', help='Resume from last.pt in the same output directory')
        command.add_argument('--dropout', type=float, default=0.2)
        command.add_argument('--weight-decay', type=float, default=1e-4)
        command.add_argument('--lr-scheduler', choices=['plateau','none'], default='plateau',
                             help='Validation-MSE learning-rate scheduler; none keeps a fixed LR')
        command.add_argument('--lr-factor', type=float, default=0.5)
        command.add_argument('--lr-patience', type=int, default=3,
                             help='Allowed non-improving epochs before reducing LR; independent of early stopping')
        command.add_argument('--min-lr', type=float, default=1e-6)
    for command in [prep, training, inference, testing, complete]:
        command.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    return root


if __name__ == '__main__':
    args = parser().parse_args()
    {'prepare':prepare, 'train':train, 'predict':predict, 'test':test, 'all':run_all}[args.command](args)
