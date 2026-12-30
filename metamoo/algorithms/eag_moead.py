"""External archive guided decomposition for combinatorial optimization."""

import numpy as np

from metamoo.algorithms.moead import MOEAD
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.pareto import rank_agents


class EAGMOEAD(MOEAD):
    """Invest in subproblems that supplied recent external survivors."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, learning_period=8, n_neighbors=None, **kwargs):
        if not isinstance(learning_period, int) or learning_period < 1:
            raise ValueError("learning_period must be positive")
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, aggregation="weighted_sum", **kwargs)
        self.learning_period = learning_period
        self.selector = Nsga2Selector()

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.external = list(self.pop.agents)
        self.success = np.zeros((self.learning_period, self.pop_size), int)

    def probabilities(self):
        score = self.success.sum(axis=0) + 1e-6
        p = score / score.sum() + 0.002
        return p / p.sum()

    def learn(self, epoch, children, origin):
        pool = self.external + children
        self.external = self.selector.do(pool, rank_agents(pool, self.pop_size), self.pop_size)
        survivors = set(self.external)
        admitted = np.array([a in survivors for a in children])
        self.success[(epoch - 1) % self.learning_period] = np.bincount(
            origin[admitted], minlength=self.pop_size
        )
        self.archive = None
        self.update_archive(self.external)

    def evolve(self, epoch):
        origin = self.generator.choice(self.pop_size, self.pop_size, p=self.probabilities())
        pairs = np.array([self.generator.choice(self.neighbors[i], 2, replace=False) for i in origin])
        children = self.children(*pairs.T)
        for i, child in zip(origin, children):
            self.offer(child, self.neighbors[i])
        self.learn(epoch, children, origin)
