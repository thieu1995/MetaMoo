"""Use a global helper and a variable-size local auxiliary population."""

from collections import deque

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population


def positive_mean(cv):
    return cv[cv > 0].mean() if np.any(cv > 0) else 0.0


class CMEGL(CCMO):
    """Global and local auxiliary tasks with a dispersion-based stopping rule."""

    def __init__(self, epoch, pop_size, *, window=100, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(window, int) or window < 1:
            raise ValueError("window must be positive")
        self.window = window

    @property
    def initial_size(self):
        return 3 * self.pop_size

    def post_initialization_hook(self):
        self.local = Population(self.pop.agents[2 * self.pop_size :])
        self.pop = Population(self.pop.agents[: 2 * self.pop_size])
        super().post_initialization_hook()
        self.local_fit = SPEA2.fitness(self.local.get_costs(), self.local.get_cv())[0]
        self.limit = positive_mean(self.pop.get_cv())
        self.stopped = False
        self.spreads = deque(maxlen=self.window + 1)

    def evolve(self, epoch):
        n = self.pop_size
        if not self.stopped:
            self.spreads.append(self.helper.get_costs().std(0, ddof=1))
            self.stopped = len(self.spreads) > self.window and np.all(np.std(self.spreads, 0, ddof=1) < 0.5)
        main = self.breed(self.pop, self.primary_scores, (n + 1) // 2)
        global_new = [] if self.stopped else self.breed(self.helper, self.helper_scores, n // 2)
        count = min(len(self.local.agents), n // 2)
        local_new = self.breed(self.local, self.local_fit, count) if count >= 2 else []
        for batch in (global_new + local_new, main):
            pool = self.pop.agents + batch
            self.pop, self.primary_scores = strength_selection(pool, n, Population(pool).get_cv())
        new = main + global_new + local_new
        if not self.stopped:
            self.helper, self.helper_scores = strength_selection(self.helper.agents + new, n)
        valid = [a for a in self.local.agents + new if a.cv <= self.limit]
        self.local = Population(valid)
        self.local_fit = np.empty(0)
        if valid:
            values = np.column_stack((self.local.get_costs(), self.local.get_cv()))
            self.local, self.local_fit = strength_selection(valid, n, values=values)
        self.limit = positive_mean(Population(main).get_cv())
