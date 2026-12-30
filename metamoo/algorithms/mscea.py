"""Evolve a helper problem with separate constraint boundaries."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.distance import shifted_distances
from metamoo.utils.selection import normalize


def boundary(start, time, power):
    if time >= 1:
        return np.zeros_like(start)
    return np.maximum(0, start * np.exp(-np.log1p(start / 1e-8) * time**power) - 1e-8)


def density(f):
    d = shifted_distances(normalize(f))
    k = min(len(f) - 1, int(len(f) ** 0.5))
    return 1 / (np.partition(d, k, axis=1)[:, k] + 2)


class MSCEA(CCMO):
    """Helper problem with delayed exponential constraint tightening."""

    def __init__(self, epoch, pop_size, *, power=5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not power > 0:
            raise ValueError("power must be positive")
        self.power = power

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.start = np.maximum(0, np.stack([p.get_constraints().max(0) for p in (self.pop, self.helper)]))
        self.start[self.start == 0] = 1
        self.limits = self.start.copy()
        self.maximum = self.helper.get_cv().max()
        self.delay = 0
        self.helper_scores = SPEA2.fitness(
            np.column_stack((density(self.helper.get_costs()), self.helper.get_cv()))
        )[0]
        self.record()

    def record(self):
        valid = [a for a in self.pop.agents + self.helper.agents if a.cv == 0]
        if valid:
            self.update_archive(valid)

    def select(self, pool, task):
        pop = Population(pool)
        mask = np.all(pop.get_constraints() <= self.limits[task], axis=1)
        enough = mask.sum() > self.pop_size
        if enough:
            pool = [a for a, ok in zip(pool, mask) if ok]
            pop = Population(pool)
        cv, f = pop.get_cv(), pop.get_costs()
        if task:
            return strength_selection(
                pool, self.pop_size, values=np.column_stack((f if enough else density(f), cv))
            )
        if enough:
            return strength_selection(pool, self.pop_size, cv)
        ids = cv.argsort(kind="stable")[: self.pop_size]
        return Population([pool[i] for i in ids]), cv[ids]

    def evolve(self, epoch):
        n = self.pop_size
        worst = self.helper.get_cv().max()
        for i, pop in enumerate((self.pop, self.helper)):
            if i and worst > self.maximum:
                self.delay += 1
            elif (pop.get_constraints() <= self.limits[i]).all():
                if i:
                    self.delay = 0
            else:
                continue
            self.limits[i] = boundary(
                self.start[i], (epoch + 1 - i * self.delay) / (self.epoch + 1), self.power
            )
        self.maximum = worst
        scores = np.maximum(0, self.pop.get_constraints() - self.limits[0]).sum(1)
        new = self.breed(self.pop, scores, (n + 1) // 2) + self.breed(self.helper, self.helper_scores, n // 2)
        self.pop, self.primary_scores = self.select(self.pop.agents + new, 0)
        self.helper, self.helper_scores = self.select(self.helper.agents + new, 1)
        self.record()
