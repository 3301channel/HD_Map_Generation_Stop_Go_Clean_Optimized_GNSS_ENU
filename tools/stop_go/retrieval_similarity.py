"""Bounded, directed memoization for one immutable descriptor schedule."""

import numpy as np


class DirectedSimilarityCache:
    """Reuse the unchanged similarity function without assuming symmetry.

    A dense float64 table plus validity bytes needs about 11.65 MiB for 1,165
    descriptors. Above ``maximum_bytes`` a direct-mapped table evicts collisions
    instead of growing. Eviction only repeats computation; it never changes a
    score. The budget bounds NumPy buffers; index metadata is O(descriptors).

    Similarity must return a deterministic Python float, as descriptor_similarity
    does, and descriptors must remain unchanged during this cache's lifetime.
    A fresh cache belongs to each pair_schedule invocation, never to a process.
    """

    def __init__(self, descriptors, similarity, maximum_bytes=16 * 1024 * 1024):
        if maximum_bytes < 16:
            raise ValueError('similarity cache maximum_bytes must be at least 16')
        self._descriptors = descriptors
        self._similarity = similarity
        self._positions = {index: position for position, index in enumerate(descriptors)}
        self._size = len(self._positions)
        cells = self._size * self._size
        self._dense = cells * 9 <= maximum_bytes
        capacity = cells if self._dense else int(maximum_bytes) // 16
        self._scores = np.empty(capacity, dtype=np.float64)
        self._valid = np.zeros(capacity, dtype=np.bool_) if self._dense else None
        self._keys = None if self._dense else np.full(capacity, -1, dtype=np.int64)
        self.requests = 0
        self.evaluations = 0
        self.hits = 0
        self.evictions = 0
        self.cached_entries = 0

    def __call__(self, target_index, source_index):
        self.requests += 1
        key = self._positions[target_index] * self._size + self._positions[source_index]
        slot = key if self._dense else key % len(self._scores)
        present = self._valid[slot] if self._dense else self._keys[slot] == key
        if present:
            self.hits += 1
            return float(self._scores[slot])
        self.evaluations += 1
        score = self._similarity(self._descriptors[target_index], self._descriptors[source_index])
        self._scores[slot] = score
        if self._dense:
            self._valid[slot] = True
            self.cached_entries += 1
        else:
            if self._keys[slot] == -1:
                self.cached_entries += 1
            else:
                self.evictions += 1
            self._keys[slot] = key
        return score

    def stats(self):
        """Return counters without retaining descriptors outside this schedule."""
        metadata = self._valid if self._dense else self._keys
        return dict(requests=self.requests, evaluations=self.evaluations,
                    hits=self.hits, evictions=self.evictions,
                    cached_entries=self.cached_entries, capacity=len(self._scores),
                    storage_bytes=self._scores.nbytes + metadata.nbytes,
                    mode='dense' if self._dense else 'direct_mapped')
