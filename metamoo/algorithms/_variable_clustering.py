"""Classify decision variables by their local objective response."""

import numpy as np

from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.pareto import rank_agents


class VariableClustering:
    """Group nearly linear response curves by the angle of their principal axis."""

    def classify(self):
        front = self.pop.get_costs()[rank_agents(self.pop.agents, 1)[0]]
        scale = np.ptp(front, axis=0)
        if not scale.all():
            scale = np.ones_like(scale)
        p = self.problem
        start = self.pop.get_solutions()[self.generator.integers(self.pop_size, size=self.samples)]
        angle = np.empty((p.n_dims, self.samples))
        error = np.empty_like(angle)
        for j in range(p.n_dims):
            x = np.repeat(start, self.probes, axis=0)
            x[:, j] = self.generator.uniform(p.lb[j], p.ub[j], len(x))
            y = Population(self.make_agents(x)).get_costs().reshape(self.samples, self.probes, -1) / scale
            _, s, v = np.linalg.svd(y - y.mean(1, keepdims=True), full_matrices=False)
            error[j] = np.linalg.norm(s[:, 1:], axis=1)
            angle[j] = np.arcsin(np.clip(abs(v[:, 0].sum(1)) / np.sqrt(p.n_objs), 0, 1))
        labels, _ = kmeans(angle, 2, self.generator)
        linear = error.mean(1) < 0.01
        if len(np.unique(labels[linear])) == 2:
            winner = max([0, 1], key=lambda i: angle[linear & (labels == i)].mean())
            linear &= labels == winner
        return np.flatnonzero(~linear), np.flatnonzero(linear)
