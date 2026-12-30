"""Real-coded metamodel-assisted search, M1-2 (Deb et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import constrained_fronts
from metamoo.utils.selection import normalize


def order(f, cv):
    rank, crowd = scores_from_fronts(f, constrained_fronts(f, cv))
    return np.lexsort((-crowd, rank))


class RGAM12(SurrogateOptimizer):
    """Fit an independent response for every normalized violation."""

    def __init__(self, epoch, pop_size, *, batch=5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be positive")
        self.batch = batch

    @property
    def initial_size(self):
        return self.initial or 11 * len(self.problem.lb) - 1

    @staticmethod
    def targets(g):
        return normalize(np.maximum(g, 0))

    def evolve(self, epoch):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        n, m = f.shape
        k = min(n, self.batch)
        g = self.targets(self.pop.get_constraints())
        model = Kriging().fit(x, np.column_stack((f, g)))
        priority = order(f, self.pop.get_cv()).argsort()
        known = Population(self.evaluated).get_solutions()
        for _ in range(self.inner):
            a, b = tournaments(self.generator, priority, 2 * n).reshape(2, n)
            trials = self.mutator.batch(self.crossover.batch(x[a], x[b]))
            pool = np.vstack((x, trials))
            y = model.predict(pool)
            ranking = order(y[:, :m], np.maximum(0, y[:, m:]).sum(1))
            _, first = np.unique(y[ranking, :m], axis=0, return_index=True)
            x = pool[ranking[np.sort(first)[:n]]]
            priority = np.arange(len(x))
        points = x[unseen(x, known)[:k]]
        if len(points) < k:
            points = np.vstack((points, self.sample(k - len(points))))
        new = self.evaluate_infill(points)
        keep = order(f, self.pop.get_cv())[: n - k]
        self.pop = Population([self.pop.agents[i] for i in keep] + new)
