"""Classification and Pareto dominance for preselection (Zhang et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Agent, Population
from metamoo.utils.pareto import rank_agents


def ordered(pool):
    rank, crowd = scores_from_fronts(Population(pool).get_costs(), rank_agents(pool))
    return [pool[i] for i in np.lexsort((-crowd, rank))]


def vote(points, training, positive):
    nearest = cdist(points, training).argsort(axis=1, kind="stable")[:, :5]
    return (nearest < positive).mean(1) > 0.5


class CPSMOEA(GeneticOptimizer):
    """Use local classification to choose one DE trial per parent."""

    def __init__(self, epoch, pop_size, *, candidates=3, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(candidates, int) or candidates < 1:
            raise ValueError("candidates must be positive")
        self.candidates = candidates

    def post_initialization_hook(self):
        ranked = ordered(self.pop.agents)
        k = self.pop_size // 2
        self.good, self.bad = ranked[:k], ranked[-k:]

    def evolve(self, epoch):
        n, m = self.pop_size, self.candidates
        x = self.pop.get_solutions()
        a, b = self.generator.integers(n, size=(2, n * m))
        trials = np.repeat(x, m, axis=0) + 0.5 * (x[a] - x[b])
        trials = np.clip(trials, self.problem.lb, self.problem.ub)
        trials = np.array([self.mutator.do(Agent(t)).solution for t in trials])
        data = Population(self.good + self.bad).get_solutions()
        labels = vote(trials, data, len(self.good)).reshape(n, m)
        best = (labels + self.generator.random((n, m))).argmax(1)
        new = self.make_agents(trials[m * np.arange(n) + best])
        self.pop = Population(ordered(self.pop.agents + new)[:n])
        elite = set(rank_agents(new, 1)[0])
        self.good = ordered(self.good + [a for i, a in enumerate(new) if i in elite])[: n // 2]
        self.bad = ordered(self.bad + [a for i, a in enumerate(new) if i not in elite])[: n // 2]
