"""Expected improvement matrix based efficient global optimization."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging, expected_improvement
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


class EIMEGO(SurrogateOptimizer):
    def __init__(self, *args, criterion="euclidean", **kwargs):
        super().__init__(*args, **kwargs)
        if criterion not in ("euclidean", "max", "hypervolume"):
            raise ValueError("Unknown expected improvement criterion")
        self.criterion = criterion

    @property
    def initial_size(self):
        return self.initial or 11 * self.problem.n_dims - 1

    def score(self, mean, std, front):
        # Stream the matrix one incumbent at a time to bound memory.
        scores = np.full(len(mean), np.inf)
        for point in front:
            ei = expected_improvement(mean, std, point)
            if self.criterion == "euclidean":
                gain = np.linalg.norm(ei, axis=1)
            elif self.criterion == "max":
                gain = ei.max(axis=1)
            else:
                gain = (1.1 - point + ei).prod(axis=1) - np.prod(1.1 - point)
            scores = np.minimum(scores, gain)
        return scores

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        f = normalize(self.pop.get_costs())
        model = Kriging().fit(x, f)
        front = f[front_indices(f, 1)[0]]

        def acquisition(points):
            return self.score(*model.predict(points, True), front)

        self.evaluate_infill(self.maximize(acquisition))
        self.pop = Population(list(self.evaluated))
