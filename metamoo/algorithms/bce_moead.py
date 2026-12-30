"""Bi-criterion evolution with limited MOEA/D replacement."""

import numpy as np

from metamoo.algorithms.bce_ibea import ParetoExploration
from metamoo.algorithms.moead import LimitedMOEAD


class BCEMOEAD(ParetoExploration, LimitedMOEAD):
    """Cooperate through an independent Pareto population and decomposition incumbents."""

    def __init__(self, *args, aggregation="inverse", **kwargs):
        super().__init__(*args, aggregation=aggregation, **kwargs)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.maintain(self.pop.agents)

    def insert_explorer(self, child):
        self.ideal = np.minimum(self.ideal, child.costs)
        indices = self.generator.permutation(self.pop_size)
        chosen = self.replacements(child, indices)[:1]
        for j in chosen:
            self.pop.agents[j] = child.copy()
            self.costs[j] = child.costs

    def evolve(self, epoch):
        children = self.explore()
        for child in children:
            self.insert_explorer(child)
        for i in range(self.pop_size):
            indices = self.mating_pool(i)
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.maintain(self.archive + children)
