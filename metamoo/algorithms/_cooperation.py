"""Variation and selection shared by cooperating populations."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Agent, Population


def tournaments(rng, scores, count):
    a, b = rng.integers(len(scores), size=(2, count))
    return np.where(scores[a] <= scores[b], a, b)


def strength_selection(agents, size, cv=None, values=None):
    values = np.array([a.costs for a in agents]) if values is None else values
    fitness, distance = SPEA2.fitness(values, cv)
    keep = np.asarray(SPEA2.survivors(fitness, distance, size))
    keep = keep[fitness[keep].argsort(kind="stable")]
    return Population([agents[j] for j in keep]), fitness[keep]


class CooperativeOptimizer(GeneticOptimizer):
    """Generate offspring from any independent population without changing the main one."""

    def __init__(self, epoch, pop_size, *, variation="ga", scale=0.5, cr=1.0, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if variation not in ("ga", "de") or not (0 < scale <= 2 and 0 <= cr <= 1):
            raise ValueError("Invalid variation settings")
        self.variation, self.scale, self.cr = variation, scale, cr

    def breed(self, pop, scores, n, variation=None):
        op = variation or self.variation
        a, b = tournaments(self.generator, scores, 2 * n).reshape(2, n)
        if op == "ga":
            return [self.offspring([pop.agents[i], pop.agents[j]]) for i, j in zip(a, b)]
        x = pop.get_solutions()
        target = x[np.arange(n) % len(x)]
        mutant = target + self.scale * (x[a] - x[b])
        mask = self.generator.random(mutant.shape) < self.cr
        trial = np.where(mask, mutant, target)
        return self.make_agents([self.mutator.do(Agent(row)).solution for row in trial])
