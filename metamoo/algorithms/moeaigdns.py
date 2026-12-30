"""Enhanced IGD and nondominated sorting (Tian et al., 2016)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.armoea import enhanced_survivors, spread
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.utils.pareto import rank_agents


class MOEAIGDNS(GeneticOptimizer):
    """Enhanced IGD against a separate, angle-spaced nondominated set."""

    def post_initialization_hook(self):
        self.reference_agents = []
        self.refresh(self.pop.agents)

    def refresh(self, children):
        pool = self.reference_agents + children
        front = [pool[i] for i in rank_agents(pool, 1)[0]]
        f, idx = np.unique([a.costs for a in front], axis=0, return_index=True)
        limit = 5 * self.pop_size
        seeds = np.unique(f.argmax(axis=0))
        if len(seeds) > limit:
            seeds = self.generator.choice(seeds, limit, replace=False)
        keep = spread(f, seeds, limit)
        self.references = f[keep]
        self.reference_agents = [front[i] for i in idx[keep]]

    def evolve(self, epoch):
        children = self.children(*self.generator.integers(self.pop_size, size=(2, self.pop_size)))
        self.refresh(children)
        self.pop = enhanced_survivors(
            self.pop.agents + children, self.pop_size, lambda f: cdist(f, self.references)
        )
