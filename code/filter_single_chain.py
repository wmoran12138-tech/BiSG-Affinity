"""Select single-chain pairs from a deduplicated pKd table."""
import argparse
import csv
import math
from pathlib import Path


FIELDS = ('pair_id', 'protein_a_sequence', 'protein_b_sequence', 'pKd', 'split')
AMINO_ACIDS = set('ACDEFGHIKLMNPQRSTVWY')


def filter_single_chain(source, output):
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError('Input needs pair_id, protein_a_sequence, protein_b_sequence, pKd and split')
        rows = list(reader)

    retained = []
    seen = set()
    for row in rows:
        identifier = row['pair_id']
        if not identifier or identifier in seen:
            raise ValueError(f'Empty or duplicate pair ID: {identifier!r}')
        seen.add(identifier)
        sequences = (row['protein_a_sequence'], row['protein_b_sequence'])
        if any(':' in sequence for sequence in sequences):
            continue
        if any(not sequence or set(sequence) - AMINO_ACIDS for sequence in sequences):
            raise ValueError(f'Expected standard amino acids in pair {identifier}')
        if not math.isfinite(float(row['pKd'])) or row['split'] not in {'train', 'val', 'test'}:
            raise ValueError(f'Invalid pKd or split in pair {identifier}')
        retained.append([row[field] for field in FIELDS])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(retained)
    print(f'Retained {len(retained)} single-chain pairs; removed {len(rows) - len(retained)} multichain pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    filter_single_chain(args.input, args.output)
