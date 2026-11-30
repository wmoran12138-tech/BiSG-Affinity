"""Training logs, prediction annotations and reproducible epoch-boundary resume."""
import contextlib
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import torch


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


@contextlib.contextmanager
def training_log(output):
    Path(output).mkdir(parents=True, exist_ok=True)
    with (Path(output)/'training.log').open('a', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                yield
            except BaseException:
                traceback.print_exc()
                raise


def rng_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), *state[2:]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    name, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def annotate(predictions, source):
    lookup = {r['sample_id']: r for r in source}
    for record in predictions:
        row = lookup[record['sample_id']]
        error = record['predicted_pKd']-record['true_pKd'] if record['true_pKd'] != '' else ''
        record.update(protein_a=row['protein_a'], protein_b=row['protein_b'], split=row.get('split',''),
                      error=error, absolute_error=abs(error) if error != '' else '')
    return predictions


def experiments(folder, write_csv):
    """Rebuild a comparison table from persisted per-run summaries."""
    folder = Path(folder)
    rows = []
    for path in sorted(folder.glob('*/run_summary.json')):
        summary = json.loads(path.read_text(encoding='utf-8'))
        args = summary['arguments']
        row = dict(run=path.parent.name, best_epoch=summary['best_epoch'],
                   completed_epochs=summary['completed_epochs'], stop_reason=summary['stop_reason'],
                   elapsed_seconds=summary['elapsed_seconds'])
        row.update({key: args[key] for key in ['lr','dropout','weight_decay','batch_size','hidden_dim','patience','seed']})
        row['lr_scheduler'] = args.get('lr_scheduler', 'none')
        row.update(regression_loss=args.get('regression_loss', 'huber'),
                   rank_weight=args.get('rank_weight', 0.), rank_min_gap=args.get('rank_min_gap', 0.5))
        row.update({key: args.get(key) for key in ['lr_factor','lr_patience','min_lr']})
        row.update({f'val_{key}': summary['validation'].get(key) for key in
                    ['huber','mse','rmse','mae','pearson','spearman','ci',
                     'r2','bias','within_0_5_pct','within_1_0_pct','high_mse','high_bias',
                     'fixed_spearman','fixed_eligible_anchors','fixed_rankable_anchors']})
        rows.append(row)
    if rows:
        temporary = folder/'experiments.csv.tmp'
        write_csv(temporary, rows)
        temporary.replace(folder/'experiments.csv')
