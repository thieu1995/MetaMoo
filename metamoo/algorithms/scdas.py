"""Self-controlling dominance area of solutions."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.utils.pareto import front_indices


def votes(f):
    x = f - f.min(axis=0)
    gap = (x.max(axis=0) - x) + 0.01
    perpendicular = np.sqrt(np.maximum(0, np.sum(x * x, axis=1, keepdims=True) - x * x))
    ratio = perpendicular / gap
    relation = np.ones((len(f), len(f)), bool)
    for column in ratio.T:
        relation &= column[:, None] < column
    return relation.sum(axis=0)


class SCDAS(RankedGA):
    def ranking(self, f, epoch):
        layers = []
        for front in front_indices(f):
            count = votes(f[front])
            layers.extend(np.asarray(front)[count == level] for level in np.unique(count))
        return scores_from_fronts(f, layers)
