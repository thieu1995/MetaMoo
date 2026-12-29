"""Balanced NSGA-II, arXiv:2412.11931."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.distance import calculate_crowding_distance


class BalancedSelector(Nsga2Selector):
    def truncate(self, front, size):
        distance = calculate_crowding_distance(front)
        threshold = np.partition(distance, -size)[-size]
        keep = np.flatnonzero(distance > threshold).tolist()
        groups = {}
        for i in np.flatnonzero(distance == threshold):
            groups.setdefault(tuple(front[i].costs), []).append(i)
        quota = (size - len(keep)) // len(groups)
        pool = []
        for group in groups.values():
            self.generator.shuffle(group)
            keep.extend(group[:quota])
            pool.extend(group[quota:])
        keep.extend(self.generator.choice(pool, size - len(keep), replace=False))
        return keep


class BalancedNSGA2(NSGA2):
    """Balance identical objective vectors in the cutoff crowding class."""

    selector_type = BalancedSelector
