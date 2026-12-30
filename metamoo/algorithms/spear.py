"""SPEA/R (Jiang and Yang, 2017)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix
from metamoo.utils.ref_point import generate_reference_points
from metamoo.utils.selection import angles, normalize, region_rounds


def layered_directions(m, k):
    """Interpolate along the edges of concentric scaled simplexes."""
    center = np.full((1, m), 1 / m)
    result = [center]
    for r in range(1, k + 1):
        vertices = center + r / k * (np.eye(m) - center)
        edge = np.roll(vertices, -1, axis=0) - vertices
        result.extend(vertices + t / (r + 1) * edge for t in range(r + 1))
    return np.vstack(result)


class SPEAR(GeneticOptimizer):
    """Strength Pareto evolution with restricted mating and reference directions."""

    def __init__(self, *args, layers=None, candidates=20, **kwargs):
        super().__init__(*args, **kwargs)
        if any(not isinstance(i, int) or i < 1 for i in (candidates, layers if layers is not None else 1)):
            raise ValueError("layers and candidates must be positive integers")
        self.layers, self.candidates = layers, candidates

    def post_initialization_hook(self):
        m = self.problem.n_objs
        if m == 2:
            self.ref_points = generate_reference_points(2, self.pop_size - 1)
        else:
            k = self.layers or 1
            while self.layers is None and 1 + m * k * (k + 3) // 2 < self.pop_size:
                k += 1
            self.ref_points = layered_directions(m, k)
        separation = angles(self.ref_points, self.ref_points)
        np.fill_diagonal(separation, np.inf)
        self.theta = separation.min(axis=1).max()

    @staticmethod
    def fitness(values, labels, angle, theta):
        dom = dominance_matrix(values)
        same = labels[:, None] == labels
        local = dom & same
        local_raw = local.T @ local.sum(axis=1)
        global_raw = dom.T @ dom.sum(axis=1)
        return local_raw + global_raw * (same.sum(axis=1) > 1) + angle / (angle + theta)

    def evolve(self, epoch):
        x = self.pop.get_costs()
        distance = cdist(x, x)
        n = len(x)
        mates = []
        for i in range(n):
            pool = self.generator.choice(n - 1, min(self.candidates, n - 1), replace=False)
            pool += pool >= i
            mates.append(pool[distance[i, pool].argmin()])
        pool = self.pop.agents + self.children(np.arange(n), mates)
        values = normalize(Population(pool).get_costs())
        angle = angles(values, self.ref_points)
        labels = angle.argmin(axis=1)
        score = self.fitness(values, labels, angle.min(axis=1), self.theta)
        keep = region_rounds(labels, score, n)
        self.pop = Population([pool[i] for i in keep])
