"""Training-only exact-protein ranking and descriptive validation diagnostics."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from scipy.stats import spearmanr


def canonical_pairs(rows, index):
    return {r['sample_id']: tuple(sorted(index['proteins'][r[k]]['sequence_sha256']
                                       for k in ('protein_a', 'protein_b'))) for r in rows}


def same_protein_ranking(prediction, ids, pairs, targets, min_gap=0.5):
    """Rank normalized predictions; select comparisons using original pKd labels.

    Average comparisons within each anchor, then average eligible anchors.
    Repeated/reversed measurements of the same sequence pair are not compared.
    """
    groups = defaultdict(list)
    for i, sample_id in enumerate(ids):
        for anchor in set(pairs[sample_id]):
            groups[anchor].append(i)
    losses, covered, anchors = [], set(), set()
    comparison_count = 0
    for anchor, members in groups.items():
        left, right, signs = [], [], []
        for i, j in combinations(members, 2):
            if pairs[ids[i]] == pairs[ids[j]]:
                continue
            delta = targets[ids[i]] - targets[ids[j]]
            if delta == 0 or abs(delta) < min_gap:
                continue
            left.append(i)
            right.append(j)
            signs.append(1. if delta > 0 else -1.)
            covered.update((ids[i], ids[j]))
        if left:
            signed_difference = prediction.new_tensor(signs) * (prediction[left] - prediction[right])
            losses.append(torch.nn.functional.softplus(-signed_difference).mean())
            comparison_count += len(left)
            anchors.add(anchor)
    loss = torch.stack(losses).mean() if losses else prediction.sum() * 0.
    return loss, dict(comparisons=comparison_count, covered=covered, anchors=anchors)


def validation_diagnostics(predictions, pairs):
    """Original-pKd strata and macro Spearman for anchors with >=10 records."""
    valid = [r for r in predictions if r['true_pKd'] != ''
             and np.isfinite(r['true_pKd']) and np.isfinite(r['predicted_pKd'])]
    result = {}
    for name, accept in [('low', lambda y: y < 6), ('mid', lambda y: 6 <= y < 10),
                         ('high', lambda y: y >= 10)]:
        errors = np.array([r['predicted_pKd'] - r['true_pKd'] for r in valid if accept(r['true_pKd'])])
        result.update({f'{name}_n': len(errors),
                       f'{name}_mse': float(np.mean(errors**2)) if len(errors) else None,
                       f'{name}_bias': float(np.mean(errors)) if len(errors) else None})
    groups = defaultdict(list)
    for row in valid:
        for anchor in set(pairs[row['sample_id']]):
            groups[anchor].append(row)
    correlations, covered = [], set()
    eligible = 0
    for members in groups.values():
        y = [r['true_pKd'] for r in members]
        if len(y) < 10 or np.ptp(y) == 0:
            continue
        eligible += 1
        covered.update(r['sample_id'] for r in members)
        p = [r['predicted_pKd'] for r in members]
        if np.ptp(p) > 0:
            correlations.append(float(spearmanr(y, p).statistic))
    result.update(fixed_spearman=float(np.mean(correlations)) if correlations else None,
                  fixed_eligible_anchors=eligible, fixed_rankable_anchors=len(correlations),
                  fixed_unique_pairs=len(covered))
    return result
