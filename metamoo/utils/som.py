"""Self-organizing maps with a one-to-one assignment of designs to neurons."""

import numpy as np
from scipy.spatial.distance import cdist


class DecisionMap:
    def __init__(self, x, dimensions, neighbors, rate):
        if not isinstance(neighbors, int) or neighbors < 1 or not 0 <= rate <= 1:
            raise ValueError("Use positive neighbors and rate in [0,1]")
        n = len(x)
        side = int(np.ceil(n ** (1 / dimensions)))
        # Base conversion avoids constructing a full tensor grid in many objectives.
        grid = np.array([[(j // side**k) % side for k in range(dimensions)] for j in range(n)])
        self.distance = cdist(grid, grid)
        self.near = self.distance.argsort(axis=1)[:, 1 : neighbors + 1]
        self.weights = x.copy()
        self.samples = x.copy()
        self.rate, self.radius = rate, side / 2

    def assign(self, x, rng, epoch, epochs):
        for i, row in enumerate(self.samples):
            progress = (epoch + (i + 1) / len(x)) / (epochs + 1)
            best = np.linalg.norm(self.weights - row, axis=1).argmin()
            d = self.distance[best]
            mask = d < self.radius * (1 - progress)
            gain = self.rate * (1 - progress) * np.exp(-d[mask, None])
            self.weights[mask] += gain * (row - self.weights[mask])
        cost = cdist(x, self.weights)
        assignment = np.empty(len(x), int)
        for i in rng.permutation(len(x)):
            j = cost[i].argmin()
            assignment[j] = i
            cost[:, j] = np.inf
        self.known = set(map(tuple, x))
        return assignment

    def observe(self, x):
        self.samples = [row for row in np.unique(x, axis=0) if tuple(row) not in self.known]
