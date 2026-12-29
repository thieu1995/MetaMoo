"""NSGA-II using current crowding distance (Zheng and Doerr, 2022)."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.distance import calculate_crowding_distance


class CurrentSelector(Nsga2Selector):
    def truncate(self, front, size):
        remaining = np.arange(len(front))
        costs = np.array([a.costs for a in front])
        while len(remaining) > size:
            scores = calculate_crowding_distance(costs[remaining])
            drop = self.generator.choice(np.flatnonzero(scores == scores.min()))
            remaining = np.delete(remaining, drop)
        return remaining.tolist()


class CurrentNSGA2(NSGA2):
    """Recompute crowding after each deletion from the splitting front."""

    selector_type = CurrentSelector
