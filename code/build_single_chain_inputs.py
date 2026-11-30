"""Build complete training manifests from the cleaned single-chain CSV (stdlib only)."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

FIELDS = ['sample_id', 'protein_a', 'protein_b', 'label', 'label_type', 'unit', 'split']


def write_table(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(source, roots, output, path_maps=()):
    with Path(source).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'pair_id', 'protein_a_sequence', 'protein_b_sequence', 'pKd', 'split'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing source columns: {required}')
        rows = list(reader)
    if not rows:
        raise ValueError('Empty dataset')
    lookup = {}
    for root in roots:
        if not Path(root).is_dir():
            raise FileNotFoundError(root)
        print(f'Scanning PDB directory: {root}', flush=True)
        for path in sorted(Path(root).rglob('*unrelaxed_rank_001*.pdb')):
            identifier = path.name.split('_unrelaxed_rank_001')[0]
            if identifier not in lookup or path.parent.name == identifier:
                resolved = path.resolve()
                mapped = str(resolved)
                for local, container in path_maps:
                    try:
                        relative = resolved.relative_to(Path(local).resolve())
                    except ValueError:
                        continue
                    mapped = container.rstrip('/') + '/' + relative.as_posix()
                    break
                lookup[identifier] = mapped
    proteins, pairs, pending, seen, assignments = {}, [], [], set(), {}
    for row in rows:
        sample_id = row['pair_id'].strip()
        if not sample_id or sample_id in seen:
            raise ValueError(f'Empty/duplicate sample ID: {sample_id}')
        seen.add(sample_id)
        label = float(row['pKd'])
        if not math.isfinite(label) or row['split'] not in {'train', 'val', 'test'}:
            raise ValueError(f'Invalid label/split: {sample_id}')
        identifiers = []
        for side in ['a', 'b']:
            sequence = row[f'protein_{side}_sequence']
            if not sequence or set(sequence) - set('ACDEFGHIKLMNPQRSTVWY'):
                raise ValueError(f'{sample_id}/{side}: expected one standard amino-acid sequence')
            identifier = 'SEQ_' + hashlib.sha256(sequence.encode()).hexdigest()[:16].upper()
            if identifier in proteins and proteins[identifier]['sequence'] != sequence:
                raise ValueError('Sequence identifier collision')
            proteins[identifier] = dict(protein_id=identifier, sequence=sequence,
                                       pdb=lookup.get(identifier, ''), chain='')
            identifiers.append(identifier)
            if identifier not in lookup:
                pending.append(dict(sample_id=sample_id, side=side, protein_id=identifier,
                                    reason='missing_pdb'))
        key = tuple(sorted(identifiers))
        if key in assignments and assignments[key] != row['split']:
            raise ValueError(f'Sequence pair crosses splits: {sample_id}')
        assignments[key] = row['split']
        pairs.append(dict(sample_id=sample_id, protein_a=identifiers[0], protein_b=identifiers[1],
                          label=row['pKd'], label_type='pKd', unit='', split=row['split']))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output/'pairs.csv', pairs, FIELDS)
    write_table(output/'proteins.csv', list(proteins.values()), ['protein_id','sequence','pdb','chain'])
    write_table(output/'pending.csv', pending, ['sample_id','side','protein_id','reason'])
    (output/'missing_proteins.fasta').write_text(''.join(
        f'>{r["protein_id"]}\n{r["sequence"]}\n' for r in proteins.values() if not r['pdb']), encoding='utf-8')
    missing_pairs = {r['sample_id'] for r in pending}
    report = dict(source=str(source), source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                  pairs=len(pairs), unique_proteins=len(proteins),
                  splits=dict(Counter(r['split'] for r in pairs)),
                  pdb_matched_proteins=sum(bool(r['pdb']) for r in proteins.values()),
                  missing_proteins=sum(not r['pdb'] for r in proteins.values()),
                  ready_pairs=len(pairs)-len(missing_pairs), missing_pairs=len(missing_pairs),
                  complete=not pending, records_dropped=0,
                  pdb_validation='Filename matching only; prepare validates actual PDB chains and sequence')
    (output/'input_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    subset = []
    for split in ['train','val','test']:
        options = [r for r in pairs if r['split'] == split and r['sample_id'] not in missing_pairs
                   and max(len(proteins[r[k]]['sequence']) for k in ['protein_a','protein_b']) <= 250]
        options.sort(key=lambda r: sum(len(proteins[r[k]]['sequence']) for k in ['protein_a','protein_b']))
        subset.extend(options[:2])
    ids = {r[k] for r in subset for k in ['protein_a','protein_b']}
    write_table(output/'smoke_pairs.csv', subset, FIELDS)
    write_table(output/'smoke_proteins.csv', [proteins[i] for i in sorted(ids)], ['protein_id','sequence','pdb','chain'])
    write_table(output/'smoke_predict.csv', [dict(sample_id=r['sample_id'], protein_a=r['protein_a'],
                protein_b=r['protein_b']) for r in subset if r['split']=='test'], ['sample_id','protein_a','protein_b'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs/single_chain_20260926/PPB_Affinity_single_chain_pKd.csv')
    parser.add_argument('--pdb-root', action='append', required=True)
    parser.add_argument('--output', default='datasets/single_chain')
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--path-map', nargs=2, action='append', default=[], metavar=('LOCAL','CONTAINER'))
    args = parser.parse_args()
    report = build(args.source, args.pdb_root, args.output, args.path_map)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if args.require_complete and not report['complete']:
        raise SystemExit('PDB files are missing. See pending.csv; no samples were silently excluded.')


if __name__ == '__main__':
    main()
