"""Subspace segmentation coevolution (Liu et al.)."""

import numpy as np

from metamoo.algorithms._variable_clustering import VariableClustering
from metamoo.algorithms.twoarch2 import TwoArch2
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominates
from metamoo.utils.selection import angles, normalize


class SSCEA(VariableClustering, TwoArch2):
    """Alternate subspace variation with a growing convergence archive."""

    def __init__(self, epoch, pop_size, *, samples=5, probes=50, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(samples, int) or samples < 1 or not isinstance(probes, int) or probes < 2:
            raise ValueError("Use samples>=1 and probes>=2")
        self.samples, self.probes = samples, probes

    def diversity(self, pool):
        front = self.find_extreme_points(pool)
        if len(front) <= self.pop_size:
            return front
        f = Population(front).get_costs()
        keep = []
        for j, w in enumerate(np.eye(f.shape[1]) + 1e-6):
            score = (f / w).max(1) + 1e5 * f[:, j]
            score[keep] = np.inf
            keep.append(score.argmin())
            if len(keep) == self.pop_size:
                break
        x = normalize(f)
        gap = angles(x, x)
        while len(keep) < self.pop_size:
            separation = gap[:, keep].min(1)
            separation[keep] = -1
            keep.append(separation.argmax())
        return [front[i] for i in keep]

    def post_initialization_hook(self):
        self.positions, self.distance = self.classify()
        self.capacity = max(1, self.pop_size // 10)
        super().post_initialization_hook()

    def evolve(self, epoch):
        rng, n = self.generator, self.pop_size
        group = self.distance if epoch < self.epoch / 2 or rng.random() < 0.5 else self.positions
        if not len(group):
            group = np.r_[self.distance, self.positions]
        a, b = rng.integers(len(self.ca), size=(2, (n + 1) // 2))
        first = [self.ca[i] if dominates(self.ca[i], self.ca[j]) else self.ca[j] for i, j in zip(a, b)]
        other = [self.pop.agents[i] for i in rng.integers(len(self.pop.agents), size=len(first))]
        x = Population(first + other).get_solutions()
        cross = self.crossover.batch(x, np.roll(x, len(first), axis=0))
        y = Population(self.ca).get_solutions()[rng.integers(len(self.ca), size=n)]
        mut = PolynomialMutator(
            self.problem.lb[group],
            self.problem.ub[group],
            mutation_rate=0.5 / len(group),
            eta=15,
            seed=int(rng.integers(2**32)),
        )
        x[:, group] = cross[:, group]
        y[:, group] = mut.batch(y[:, group])
        new = self.make_agents(np.vstack((x[:n], y)))
        self.capacity = max(1, int(n * (0.1 + 0.9 * (epoch / self.epoch) ** 2)))
        self.ca = self.convergence(self.ca + new)
        self.pop = Population(self.diversity(self.pop.agents + new))
