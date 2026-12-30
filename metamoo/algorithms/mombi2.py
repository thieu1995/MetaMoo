"""R2 ranking with adaptive normalization (Hernández Gómez and Coello Coello)."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA
from metamoo.utils.ref_point import simplex_design


def r2_rank(x, weights):
    norm = np.linalg.norm(x, axis=1)
    best = np.full(len(x), len(x))
    for w in np.maximum(weights, 1e-6):
        order = np.lexsort((norm, (x / w).max(1)))
        best[order] = np.minimum(best[order], np.arange(len(x)))
    return best, -norm


class MOMBI2(RankedGA):
    """Maintain a sliding nadir window and per-coordinate cooldowns."""

    def __init__(self, epoch, pop_size, *, alpha=0.5, epsilon=1e-3, record_size=5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not isinstance(record_size, int)
            or record_size < 2
            or not 0 <= alpha < np.inf
            or not 0 < epsilon < np.inf
        ):
            raise ValueError("Need record_size >= 2, nonnegative alpha and positive epsilon")
        self.alpha, self.epsilon, self.record_size = alpha, epsilon, record_size

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.weights = simplex_design(f.shape[1], len(f))
        self.ideal, self.upper = f.min(0), f.max(0)
        self.record = np.tile(self.upper, (self.record_size, 1))
        self.cooldown = np.zeros(f.shape[1], int)
        super().post_initialization_hook()

    def ranking(self, f, epoch):
        span = self.upper - self.ideal
        return r2_rank((f - self.ideal) / np.where(span > 0, span, 1), self.weights)

    def update(self, f):
        self.ideal = np.minimum(self.ideal, f.min(0))
        nadir = f.max(0)
        self.record = np.vstack((self.record[1:], nadir))
        variance = self.record.var(0)
        blocked = self.cooldown > 0
        self.cooldown = np.maximum(self.cooldown - 1, 0)
        if variance.max() > self.alpha:
            self.upper.fill(nadir.max())
            return
        collapsed = self.upper - self.ideal < self.epsilon
        expand = (~collapsed) & (nadir > self.upper)
        shrink = ~(collapsed | expand | blocked) & (variance == 0)
        self.upper[collapsed] = self.upper.max()
        self.upper[expand] = 2 * nadir[expand] - self.upper[expand]
        self.upper[shrink] = (self.upper[shrink] + self.record.max(0)[shrink]) / 2
        self.cooldown[collapsed | expand | shrink] = self.record_size

    def post_evolve_hook(self, epoch):
        self.update(self.pop.get_costs())
