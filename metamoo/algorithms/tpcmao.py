"""Transfer feasible solutions between populations and relax a third search."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer
from metamoo.algorithms.spea2_sde import SPEA2SDE
from metamoo.core.prototype import Population


def choose(pool, n, mode, epsilon=0):
    f = Population(pool).get_costs()
    cv = Population(pool).get_cv()
    if mode == "relaxed":
        cv = np.where(cv <= epsilon, 0, cv)
    scores, d = SPEA2SDE.fitness(f, None if mode == "free" else cv)
    if mode == "relaxed":
        scores[f.argmin(0)] = 0
    ids = np.flatnonzero(scores < 1)
    if len(ids) < n:
        ids = scores.argsort(kind="stable")[:n]
    while len(ids) > n:
        gap = np.sort(d[np.ix_(ids, ids)], axis=1)
        ids = np.delete(ids, np.lexsort(gap.T[::-1])[0])
    return Population([pool[i] for i in ids]), scores[ids]


class TPCMaO(CooperativeOptimizer):
    """Conditional knowledge transfer with a third epsilon-constrained population."""

    @property
    def initial_size(self):
        return 3 * self.pop_size

    def post_initialization_hook(self):
        n = self.pop_size
        pool = self.pop.agents
        self.pop, self.primary = choose(pool[:n], n, "strict")
        self.helper, self.free = choose(pool[n : 2 * n], n, "free")
        self.third, self.relaxed = choose(pool[2 * n :], n, "free")
        self.start = self.epsilon = self.third.get_cv().max() or 1.0
        self.elites = [a for a in self.third.agents if not a.cv]

    def evolve(self, epoch):
        n = self.pop_size
        a = self.breed(self.pop, self.primary, (n + 1) // 2)
        b = self.breed(self.helper, self.free, n // 2)
        trial, _ = choose(self.helper.agents + b, n, "strict")
        transfer = b
        if (trial.get_cv() == 0).mean() > 0.5:
            transfer = [trial.agents[i] for i in self.generator.choice(n, n // 2, replace=False)]
        self.pop, self.primary = choose(self.pop.agents + a + transfer, n, "strict")
        self.helper, self.free = choose(self.helper.agents + b + a, n, "free")
        t = epoch / self.epoch
        if t >= 0.9:
            self.epsilon = 0.0
        elif (self.third.get_cv() <= 0.02).mean() < 0.9:
            self.epsilon *= 0.9
        else:
            self.epsilon = self.start * (1 - t / 0.9) ** 2
        new = self.breed(self.third, self.relaxed, n)
        self.third, self.relaxed = choose(self.third.agents + new, n, "relaxed", self.epsilon)
        pool = self.third.agents + (self.pop.agents if epoch == self.epoch else [])
        self.elites += [a for a in pool if a.cv == 0]
        if self.elites:
            self.elites = choose(self.elites, n, "strict")[0].agents
            self.archive = self.find_extreme_points(self.elites)
