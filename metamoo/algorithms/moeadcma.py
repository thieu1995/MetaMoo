"""Covariance-assisted decomposition (Li et al.)."""

import numpy as np

from metamoo.algorithms.moead_de import MOEADDE
from metamoo.utils.clustering import kmeans
from metamoo.utils.cma import GaussianStrategy
from metamoo.utils.ref_point import simplex_design


class MOEADCMA(MOEADDE):
    """Assign one covariance strategy to each cluster of scalar subproblems."""

    def __init__(self, epoch, pop_size, *, groups=5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(groups, int) or groups < 1:
            raise ValueError("groups must be positive")
        self.groups = groups

    def initial_weights(self):
        w = 1 / np.maximum(simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs), 1e-6)
        return w / w.sum(1, keepdims=True)

    def restart(self, group):
        i = self.generator.choice(group)
        self.strategies[i] = (group, GaussianStrategy(self.pop.agents[i].solution, self.batch))

    def post_initialization_hook(self):
        super().post_initialization_hook()
        labels, _ = kmeans(self.weights, self.groups, self.generator)
        self.batch = 4 + int(3 * np.log(self.problem.n_dims))
        self.strategies = {}
        for j in np.unique(labels):
            self.restart(np.flatnonzero(labels == j))

    def evolve(self, epoch):
        children = []
        restart = []
        for i in range(self.pop_size):
            if i in self.strategies:
                group, state = self.strategies[i]
                ids = self.generator.permutation(self.neighbors[i])
                trials = self.make_agents(state.sample(self.generator))
                pool = trials + [self.pop.agents[i]]
                score = self.scalarize(np.array([a.costs for a in pool]), np.full(len(pool), i))
                if state.update(np.array([pool[j].solution for j in score.argsort()])):
                    del self.strategies[i]
                    restart.append(group)
            else:
                ids = self.mating_pool(i)
                trials = [self.propose(i, ids)]
            for a in trials:
                self.offer(a, ids)
            children += trials
        for group in restart:
            self.restart(group)
        self.update_archive(children)
