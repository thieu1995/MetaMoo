"""Model-assisted S-metric infill (Ponweiser et al.)."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import front_indices
from metamoo.utils.volume import improvement, reference_margin


def s_metric(point, front, ref, epsilon, samples=None):
    gap = point - front
    blockers = (gap >= 0).all(axis=1)
    if not blockers.any():
        blockers = (gap >= -epsilon).all(axis=1)
    if blockers.any():
        return -(np.prod(1 + np.maximum(gap[blockers], 0), axis=1) - 1).sum()
    return improvement(point, front, ref, samples)


class SMSEGO(SurrogateOptimizer):
    """One lower-confidence-bound infill per model fit."""

    def __init__(self, epoch, pop_size, *, alpha=1.96, samples=2048, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= alpha < np.inf or not isinstance(samples, int) or samples < 1:
            raise ValueError("Invalid confidence multiplier or sample count")
        self.alpha, self.samples = alpha, samples

    @property
    def initial_size(self):
        return self.initial or 11 * len(self.problem.lb) - 1

    def evolve(self, epoch):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        model = Kriging(linear=True).fit(x, f)
        first = front_indices(f, 1)[0]
        front = f[first]
        ref = reference_margin(front)
        m = f.shape[1]
        epsilon = np.ptp(front, axis=0) / len(front) + (1 - 2.0 ** (-m)) * (self.epoch - epoch + 1) / 500
        unit = self.generator.random((self.samples, m)) if m > 3 else None

        def acquisition(trials):
            mean, std = model.predict(trials, True)
            return np.array([s_metric(y, front, ref, epsilon, unit) for y in mean - self.alpha * std])

        self.evaluate_infill(self.maximize(acquisition, x[first]))
        self.pop = Population(list(self.evaluated))
