"""Two-stage NSGA-II for many objectives."""

import numpy as np

from metamoo.algorithms.rpdnsga2 import RPDNSGA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import normalize, unit


def levels(x):
    intervals = 2 * x.shape[1]
    return np.maximum(1, np.ceil(normalize(x).max(axis=1) * intervals)).astype(int)


class TSNSGA2(RPDNSGA2):
    def select(self, pool, epoch):
        self.second_stage = epoch > 0 and (epoch + 1) / (self.epoch + 1) >= 1 - 0.6 / self.problem.n_objs
        if not self.second_stage:
            return super().select(pool, epoch)
        f = Population(pool).get_costs()
        ids = np.concatenate(rank_agents(pool, self.pop_size))
        level = levels(f[ids])
        cutoff = np.partition(level, self.pop_size - 1)[self.pop_size - 1]
        remain = ids[level <= cutoff]
        selected = []
        for w in self.directions:
            values = unit(normalize(f[remain]))
            i = (values @ w).argmax()
            selected.append(pool[remain[i]])
            remain = np.delete(remain, i)
        self.pop = Population(selected)
        self.ranks = np.empty(len(selected), int)
        for i, front in enumerate(rank_agents(selected)):
            self.ranks[front] = i
        x = unit(normalize(self.pop.get_costs()))
        labels = np.dot(x, self.directions.T).argmax(axis=1)
        self.scores = -np.bincount(labels)[labels]
        self.cv = self.pop.get_cv()
