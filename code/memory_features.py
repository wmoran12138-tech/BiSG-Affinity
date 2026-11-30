"""CPU feature cache for explicitly selected training/validation proteins."""
import time

from pipeline import FeatureStore


class MemoryFeatureStore(FeatureStore):
    def __init__(self, folder):
        super().__init__(folder)
        self.records = {}
        self.preload_seconds = 0.0

    def preload(self, protein_ids):
        start = time.perf_counter()
        for number, protein_id in enumerate(sorted(set(protein_ids)), 1):
            if protein_id not in self.records:
                self.records[protein_id] = super().get(protein_id)
            if number % 1000 == 0:
                print(f'CPU feature cache: {number} proteins loaded', flush=True)
        self.preload_seconds = time.perf_counter() - start
        print(f'CPU feature cache ready: {len(self.records)} proteins '
              f'in {self.preload_seconds:.1f}s', flush=True)

    def get(self, protein_id):
        # No silent file-loading fallback: the run explicitly declares its scope.
        # PairDataset clones geometry before normalization; consumers must not
        # modify these shared raw records in place.
        return self.records[protein_id]
