"""Grid-based evolutionary algorithm for many objectives."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.utils.pareto import dominance_matrix


def grid_coordinates(x, divisions):
    span = np.ptp(x, axis=0)
    low = x.min(axis=0) - span / (2 * divisions)
    width = span * (1 + 1 / divisions) / divisions
    pos = (x - low) / np.where(width > 0, width, 1)
    cells = np.floor(pos).astype(int)
    return cells, np.linalg.norm(pos - cells, axis=1)


def grid_selection(x, n, divisions):
    cells, offset = grid_coordinates(x, divisions)
    m = x.shape[1]
    rank = cells.sum(axis=1)
    distance = cdist(cells, cells, "cityblock").astype(int)
    dom = dominance_matrix(cells)
    crowd = np.zeros(len(x), int)
    active = np.ones(len(x), bool)
    chosen = []
    for _ in range(n):
        available = np.flatnonzero(active)
        idx = np.lexsort((offset[available], crowd[available], rank[available]))
        q = available[idx[0]]
        active[q] = False
        chosen.append(q)
        nearby = np.maximum(m - distance[q], 0)
        crowd += nearby
        same = distance[q] == 0
        rank[same] += m + 2
        rank[dom[q]] += m
        rest = active & ~same & ~dom[q]
        penalty = nearby * rest
        for i in np.flatnonzero(penalty):
            others = dom[i] & rest
            penalty[others] = np.maximum(penalty[others], nearby[i])
        rank += penalty
    return chosen


class GrEA(NSGA1):
    """Grid-based mating and penalized environmental selection."""

    def __init__(self, epoch, pop_size, *, divisions=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if divisions is not None and (not isinstance(divisions, int) or divisions < 1):
            raise ValueError("divisions must be positive")
        self.divisions = divisions

    def post_initialization_hook(self):
        self.div = self.divisions or (45, 15, 10, 9, 9, 8, 8, 10, 12)[min(self.problem.n_objs, 10) - 2]

    def mating(self):
        x = self.pop.get_costs()
        cells, _ = grid_coordinates(x, self.div)
        dom = dominance_matrix(x) | dominance_matrix(cells)
        crowd = np.maximum(0, x.shape[1] - cdist(cells, cells, "cityblock")).sum(axis=1)
        a, b = self.pairs(2 * self.pop_size)
        prefer = dom[a, b] | (~dom[b, a] & (crowd[a] <= crowd[b]))
        return np.where(prefer, a, b).reshape(2, -1)

    def survivors(self, pool, fronts):
        chosen = [pool[i] for f in fronts[:-1] for i in f]
        last = [pool[i] for i in fronts[-1]]
        keep = grid_selection(np.array([p.costs for p in last]), self.pop_size - len(chosen), self.div)
        return chosen + [last[i] for i in keep]
