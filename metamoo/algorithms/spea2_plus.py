"""SPEA2+ completion rule, arXiv:2606.12382, Section 2."""

import numpy as np

from metamoo.algorithms.spea2 import SPEA2


class SPEA2Plus(SPEA2):
    """Resolve equal raw fitness with iterative nearest-neighbor truncation."""

    @staticmethod
    def survivors(fitness, distances, size):
        raw = np.floor(fitness)
        keep = np.flatnonzero(raw == 0).tolist()
        if len(keep) >= size:
            return SPEA2.survivors(fitness, distances, size)
        remaining = np.flatnonzero(raw > 0)
        while len(keep) + len(remaining) > size:
            worst = remaining[raw[remaining] == raw[remaining].max()]
            # Only dominated individuals participate in completion distances.
            ordered = np.sort(distances[np.ix_(worst, remaining)], axis=1)
            discard = worst[np.lexsort(ordered.T[::-1])[0]]
            remaining = remaining[remaining != discard]
        return keep + remaining.tolist()
