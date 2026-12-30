"""Preference-inspired coevolution of goals (Wang et al.)."""

import numpy as np

from metamoo.algorithms.bico import truncate_by_distance
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def credit(f, goals):
    met = (f[:, None, :] <= goals).all(2)
    count = met.sum(0)
    solution = (met / np.maximum(count, 1)).sum(1)
    goal = np.where(count > 0, 1 / (1 + np.maximum(count - 1, 0) / max(1, len(f) - 1)), 0.5)
    return solution, goal


class PICEAg(GeneticOptimizer):
    """Share credit with a coevolving population of preference goals."""

    def __init__(self, epoch, pop_size, *, n_goals=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if n_goals is not None and (not isinstance(n_goals, int) or n_goals < 1):
            raise ValueError("n_goals must be positive")
        self.n_goals = n_goals

    def sample_goals(self, f):
        n = self.n_goals or 100 * f.shape[1]
        return self.generator.uniform(f.min(0), f.max(0) + 0.2 * np.ptp(f, axis=0), (n, f.shape[1]))

    def refresh(self, children):
        pool = (self.archive or []) + children
        front = [pool[i] for i in rank_agents(pool, 1)[0]]
        self.archive = truncate_by_distance(front, self.pop_size).agents

    def post_initialization_hook(self):
        self.goals = self.sample_goals(self.pop.get_costs())
        self.refresh(self.pop.agents)

    def evolve(self, epoch):
        children = self.children(*self.pairs(self.pop_size))
        self.refresh(children)
        pool = Population(self.pop.agents + children)
        f = pool.get_costs()
        goals = np.vstack((self.goals, self.sample_goals(f)))
        score, quality = credit(f, goals)
        self.goals = goals[np.argsort(-quality, kind="stable")[: len(self.goals)]]
        dominated = np.ones(len(f), bool)
        dominated[rank_agents(pool.agents, 1)[0]] = False
        keep = np.lexsort((-score, dominated, pool.get_cv()))[: self.pop_size]
        self.pop = Population([pool.agents[i] for i in keep])
