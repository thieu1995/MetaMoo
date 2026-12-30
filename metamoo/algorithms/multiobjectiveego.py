"""Generative Kriging on rotating reference directions."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging, expected_improvement
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize, unit


def merit(f, g, w):
    scaled = normalize(f) / np.maximum(w, 1e-6)
    score = scaled.max(axis=1) + 0.001 * scaled.sum(axis=1)
    if g.shape[1]:
        violation = np.maximum(g, 0.0)
        scale = violation.max(axis=0)
        cv = (violation / np.where(scale > 0, scale, 1)).sum(axis=1)
        feasible = cv == 0
        worst = score[feasible].max() if feasible.any() else 0.0
        score[~feasible] = worst + cv[~feasible]
    return score


class MultiObjectiveEGO(SurrogateOptimizer):
    def __init__(self, *args, alpha=0.7, directions=21, steps=5, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < alpha <= 1 or any(not isinstance(i, int) or i < 1 for i in (steps, directions)):
            raise ValueError("Invalid training fraction or direction schedule")
        self.alpha, self.directions, self.steps = alpha, directions, steps

    def post_initialization_hook(self):
        self.rays = unit(simplex_design(self.problem.n_objs, self.directions))

    def evolve(self, epoch):
        self.direction = ((epoch - 1) // self.steps) % self.directions
        w = self.rays[self.direction]
        f = self.pop.get_costs()
        x = self.pop.get_solutions()
        z = f - f.min(axis=0)
        distances = np.linalg.norm(z - (z @ w)[:, None] * w, axis=1)
        keep = distances.argsort(kind="stable")[: max(2, int(np.ceil(self.alpha * len(f))))]
        y = merit(f[keep], self.pop.get_constraints()[keep], w)
        model = Kriging().fit(x[keep], y)

        def acquisition(trials):
            mean, std = model.predict(trials, True)
            return expected_improvement(mean[:, 0], std[:, 0], y.min())

        trial = self.maximize(acquisition)
        if cdist(trial, x).min() < 1e-8:
            trial = self.maximize(lambda t: cdist(t, x).min(axis=1))
        self.evaluate_infill(trial)
        self.pop = Population(list(self.evaluated))
