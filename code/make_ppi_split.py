"""Create a fixed homology-cluster-disjoint PPI affinity split."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("train", "val", "test")
# Train : validation : test = 7 : 1 : 2.
FRACTIONS = (0.7, 0.1, 0.2)
BIN_EDGES = (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0)
MAX_HOLDOUT_GROUP_FRACTION = 0.2


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "protein_a", "protein_b", "label", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
        fields = reader.fieldnames
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("sample_id must be unique")
    for row in rows:
        if not math.isfinite(float(row["label"])):
            raise ValueError(f"Non-finite pKd: {row['sample_id']}")
    return rows, fields


def read_clusters(path, protein_ids):
    """MMseqs2 easy-cluster TSV contains representative/member ID pairs."""
    tokens = path.read_text(encoding="utf-8").split()
    if len(tokens) != 2 * len(protein_ids):
        raise ValueError("Cluster table must contain one representative/member pair per protein")
    membership = {}
    for representative, member in zip(tokens[::2], tokens[1::2]):
        if member in membership:
            raise ValueError(f"Protein occurs in multiple clusters: {member}")
        membership[member] = representative
    if set(membership) != protein_ids or not set(membership.values()) <= protein_ids:
        raise ValueError("Cluster table must cover exactly the proteins in the pair manifest")
    return membership


def components(rows, clusters=None):
    parent = {}

    def find(protein):
        parent.setdefault(protein, protein)
        if parent[protein] != protein:
            parent[protein] = find(parent[protein])
        return parent[protein]

    for row in rows:
        a, b = find(row["protein_a"]), find(row["protein_b"])
        if a != b:
            parent[b] = a
    if clusters:
        for member, representative in clusters.items():
            a, b = find(member), find(representative)
            if a != b:
                parent[b] = a
    grouped = defaultdict(list)
    members = defaultdict(set)
    for row in rows:
        root = find(row["protein_a"])
        grouped[root].append(row)
        members[root].update((row["protein_a"], row["protein_b"]))
    result = []
    for root, items in grouped.items():
        proteins = sorted(members[root])
        group_id = "ppi_" + hashlib.sha256("\n".join(proteins).encode()).hexdigest()[:16]
        histogram = [0] * (len(BIN_EDGES) + 1)
        for row in items:
            value = float(row["label"])
            histogram[sum(value >= edge for edge in BIN_EDGES)] += 1
        result.append(dict(id=group_id, rows=items, size=len(items), bins=histogram))
    return result


def balance_score(counts, bins, total, totals):
    score = 0.0
    for split_index, fraction in enumerate(FRACTIONS):
        expected = fraction * total
        score += (counts[split_index] - expected) ** 2 / expected
        for index, bin_total in enumerate(totals):
            expected_bin = fraction * bin_total
            score += 0.7 * (bins[split_index][index] - expected_bin) ** 2 / (expected_bin + 5)
    return score


def choose_assignment(groups, seed):
    total = sum(group["size"] for group in groups)
    totals = [sum(group["bins"][i] for group in groups) for i in range(len(BIN_EDGES) + 1)]
    best = None
    for trial in range(12):
        rng = random.Random(seed + trial * 104729)
        order = sorted(groups, key=lambda group: (-group["size"], rng.random()))
        counts = [0, 0, 0]
        bins = [[0] * len(totals) for _ in SPLITS]
        assignment = {}

        def change(group, split_index, sign):
            counts[split_index] += sign * group["size"]
            for index, value in enumerate(group["bins"]):
                bins[split_index][index] += sign * value

        for group in order:
            candidates = []
            for split_index in range(3):
                if split_index and group["size"] > MAX_HOLDOUT_GROUP_FRACTION * FRACTIONS[split_index] * total:
                    continue
                change(group, split_index, 1)
                score = balance_score(counts, bins, total, totals)
                change(group, split_index, -1)
                candidates.append((score, rng.random(), split_index))
            split_index = min(candidates)[2]
            assignment[group["id"]] = split_index
            change(group, split_index, 1)

        for _ in range(6):
            improved = False
            rng.shuffle(order)
            for group in order:
                current = assignment[group["id"]]
                change(group, current, -1)
                candidates = []
                for split_index in range(3):
                    if split_index and group["size"] > MAX_HOLDOUT_GROUP_FRACTION * FRACTIONS[split_index] * total:
                        continue
                    change(group, split_index, 1)
                    score = balance_score(counts, bins, total, totals)
                    change(group, split_index, -1)
                    candidates.append((score, split_index))
                selected = min(candidates)[1]
                change(group, selected, 1)
                if selected != current:
                    assignment[group["id"]] = selected
                    improved = True
            if not improved:
                break
        score = balance_score(counts, bins, total, totals)
        if all(counts) and (best is None or score < best[0]):
            best = (score, assignment.copy(), counts[:], [item[:] for item in bins])
    if best is None:
        raise ValueError("Could not create three nonempty splits")
    return best


def create(source, destination, report_path, seed, cluster_path=None):
    if destination.exists() or report_path.exists():
        raise FileExistsError("Choose new output paths; existing split files are preserved")
    rows, fields = read_pairs(source)
    protein_ids = {row[key] for row in rows for key in ("protein_a", "protein_b")}
    clusters = read_clusters(cluster_path, protein_ids) if cluster_path else None
    groups = components(rows, clusters)
    score, assignment, counts, bins = choose_assignment(groups, seed)
    output = []
    for group in groups:
        split = SPLITS[assignment[group["id"]]]
        for row in group["rows"]:
            output.append({**row, "split": split, "group_id": group["id"]})
    output.sort(key=lambda row: row["sample_id"])
    proteins = {name: set() for name in SPLITS}
    for row in output:
        proteins[row["split"]].update((row["protein_a"], row["protein_b"]))
    overlaps = {f"{a}_{b}": len(proteins[a] & proteins[b])
                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    cluster_sets = {name: set() for name in SPLITS}
    if clusters:
        for row in output:
            cluster_sets[row["split"]].update(clusters[row[key]] for key in ("protein_a", "protein_b"))
    cluster_overlaps = {f"{a}_{b}": len(cluster_sets[a] & cluster_sets[b])
                        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(overlaps.values()) or any(cluster_overlaps.values()) or len(output) != len(rows):
        raise AssertionError("Protein-disjoint split validation failed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, "group_id"])
        writer.writeheader()
        writer.writerows(output)
    report = dict(method=("shared-protein and MMseqs2 cluster connected components"
                          if clusters else "shared-protein connected components"),
                  seed=seed, fractions=dict(zip(SPLITS, FRACTIONS)),
                  input=str(source), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  cluster_table=str(cluster_path) if cluster_path else None,
                  cluster_table_sha256=hashlib.sha256(cluster_path.read_bytes()).hexdigest()
                  if cluster_path else None,
                  original_splits=dict(Counter(row["split"] for row in rows)),
                  output=str(destination), rows=len(output), groups=len(groups),
                  largest_groups=sorted((group["size"] for group in groups), reverse=True)[:10],
                  max_holdout_group_fraction=MAX_HOLDOUT_GROUP_FRACTION,
                  split_counts=dict(zip(SPLITS, counts)),
                  split_group_counts={split: len({row["group_id"] for row in output if row["split"] == split})
                                      for split in SPLITS},
                  split_pkd_stats={split: dict(mean=statistics.mean(values),
                                               std=statistics.pstdev(values))
                                   for split in SPLITS
                                   for values in [[float(row["label"]) for row in output if row["split"] == split]]},
                  pkd_bins=["<4", "4-<5", "5-<6", "6-<7", "7-<8",
                            "8-<9", "9-<10", "10-<11", "11-<12", ">=12"],
                  split_bin_counts=dict(zip(SPLITS, bins)), exact_protein_overlap=overlaps,
                  cluster_overlap=cluster_overlaps, score=score,
                  homology_clustered=bool(clusters))
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/single_chain/pairs.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/single_chain/pairs_ppi_homology90_7-1-2_seed42.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("datasets/single_chain/ppi_split_homology90_7-1-2_seed42.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--homology-clusters", type=Path,
                        default=Path("outputs/ppi_split_homology90/clusters_cluster.tsv"),
                        help="MMseqs2 easy-cluster representative/member TSV")
    args = parser.parse_args()
    print(json.dumps(create(args.input, args.output, args.report, args.seed,
                            args.homology_clusters), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
