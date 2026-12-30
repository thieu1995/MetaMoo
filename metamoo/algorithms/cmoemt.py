"""Transfer designs between three tasks with different constraint handling."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.pps import PPS
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design


class TransferPPS(PPS):
    def subproblems(self, epoch):
        n = self.pop_size
        axes = np.flatnonzero((self.weights < 1e-3).sum(1) == self.weights.shape[1] - 1)
        priority = np.unique(np.r_[axes, n // 2])
        offset = 0
        for group in np.array_split(np.arange(n), 5):
            count = min(len(group), len(priority))
            yield from np.roll(priority, -offset)[:count]
            offset += count
            yield from self.generator.integers(n, size=len(group) - count)

    def evolve(self, epoch):
        self.children_for_transfer = []
        super().evolve(epoch)

    def offer(self, child, indices):
        self.children_for_transfer.append(child)
        return super().offer(child, indices)


class CMOEMT(CCMO):
    """Transfer offspring first, followed by transfer of incumbents."""

    def __init__(self, epoch, pop_size, *, delta=0.9, window=20, max_replacements=2, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.settings = dict(delta=delta, window=window, max_replacements=max_replacements)

    @property
    def initial_size(self):
        return self.pop_size * 3

    def post_initialization_hook(self):
        n = self.pop_size
        extra = self.pop.agents[2 * n :]
        self.pop = Population(self.pop.agents[: 2 * n])
        super().post_initialization_hook()
        engine = TransferPPS(
            self.epoch,
            n,
            threshold=0.1,
            tau=0.05,
            ref_dirs=simplex_design(self.problem.n_objs, n),
            **self.settings,
        )
        engine.problem = self.problem
        seed = self.problem.seed
        engine._reset_random_state(int(self.generator.integers(2**32)))
        self.problem.seed = seed
        engine.pop = Population(extra)
        engine.repairer, engine._default_repair = self.repairer, self._default_repair
        engine.post_initialization_hook()
        self.decomposition = engine

    def evolve(self, epoch):
        n = self.pop_size
        engine = self.decomposition
        start = engine.nfe_counter
        engine.pre_evolve_hook(epoch)
        engine.evolve(epoch)
        self.nfe_counter += engine.nfe_counter - start
        new = (
            self.breed(self.pop, self.primary_scores, (n + 1) // 2)
            + engine.children_for_transfer
            + self.breed(self.helper, self.helper_scores, n // 2)
        )
        exchange = 2 * self.nfe_counter >= (3 + 2 * self.epoch) * n + 4 * n
        pool = self.pop.agents + new
        if exchange:
            pool += self.helper.agents + engine.pop.agents
        self.pop, self.primary_scores = strength_selection(pool, n, Population(pool).get_cv())
        pool = self.helper.agents + new
        if exchange:
            pool += self.pop.agents + engine.pop.agents
        self.helper, self.helper_scores = strength_selection(pool, n)
