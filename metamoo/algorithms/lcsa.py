"""Linear combination search approach (Zille)."""

import numpy as np

from metamoo.algorithms._reduced import AlternatingSearch, ReducedProblem


class LCSA(AlternatingSearch):
    """Periodically optimize one coefficient per current candidate."""

    def __init__(self, epoch, pop_size, *, interval=None, inner=30, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if interval is None:
            interval = max(30, min(100, (epoch + 1) // 10))
        if not all(isinstance(v, int) and v >= 1 for v in (interval, inner)):
            raise ValueError("interval and inner must be positive integers")
        self.interval, self.inner = interval, inner

    def evolve(self, epoch):
        self.normal(epoch)
        if epoch % self.interval == 0:
            basis = self.pop.get_solutions()
            limits = np.full(len(basis), 10.0)
            problem = ReducedProblem(self, -limits, limits, lambda weights: weights @ basis)
            self.optimize(problem, self.inner, self.pop_size)
