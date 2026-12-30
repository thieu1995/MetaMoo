"""Blend constrained and unconstrained ranks on a cosine schedule."""

import numpy as np

from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents


def preference_rank(f, fronts):
    rank, crowd = scores_from_fronts(f, fronts)
    return np.lexsort((-crowd, rank)).argsort()


class DSPCMDE(Optimizer):
    """Apply dynamic selection preference to two DE mutation strategies."""

    min_population = 4

    def __init__(self, epoch, pop_size, **kwargs):
        super().__init__(**kwargs)
        self.epoch, self.pop_size = epoch, pop_size

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        n, d = x.shape
        rng = self.generator
        best = rng.choice(rank_agents(self.pop.agents, 1)[0])
        a, b, c = np.array([rng.choice(np.delete(np.arange(n), i), 3, replace=False) for i in range(n)]).T
        elite = rng.random((n, 1)) < 0.5
        start = np.where(elite, x[a], x)
        target = np.where(elite, x[best], x[a])
        mutant = (
            start + rng.random((n, 1)) * (target - start) + rng.choice([0.6, 0.8, 1], (n, 1)) * (x[b] - x[c])
        )
        mask = rng.random(x.shape) < rng.choice([0.1, 0.2, 1], (n, 1))
        mask[np.arange(n), rng.integers(d, size=n)] = True
        trials = np.where(mask | ~elite, mutant, x)
        pool = self.pop.agents + self.make_agents(trials)
        f = Population(pool).get_costs()
        constrained = preference_rank(f, rank_agents(pool))
        free = preference_rank(f, front_indices(f))
        self.preference = (1 + np.cos(np.pi * (epoch + 1) / (self.epoch + 1))) / 2
        score = constrained + self.preference * (free - constrained)
        self.pop = Population([pool[i] for i in score.argsort(kind="stable")[:n]])
