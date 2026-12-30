"""Growing neural gas with edge ageing and optional prototype lifetime."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from metamoo.utils.selection import normalize


class GrowingGas:
    def __init__(self, initial, interval, max_age, neighbour=0.01, decay=0.9):
        self.nodes = initial.copy()
        self.errors = np.zeros(len(initial))
        self.age = np.full((len(initial), len(initial)), -1, int)
        self.life = np.zeros(len(initial), int)
        self.idle = np.zeros(len(initial), int)
        self.interval, self.max_age = max(1, int(interval)), max_age
        self.neighbour, self.decay = neighbour, decay
        self.steps = 0

    def filter(self, keep):
        if keep.sum() < 2 or keep.all():
            return
        self.nodes, self.errors = self.nodes[keep], self.errors[keep]
        self.life, self.idle = self.life[keep], self.idle[keep]
        self.age = self.age[np.ix_(keep, keep)]

    def insert(self):
        connected = self.age >= 0
        if not connected.any():
            return
        i = np.where(connected.any(1), self.errors, -1).argmax()
        j = np.where(connected[i], self.errors, -1).argmax()
        self.nodes = np.vstack((self.nodes, (self.nodes[i] + self.nodes[j]) / 2))
        self.age[i, j] = self.age[j, i] = -1
        self.age = np.pad(self.age, ((0, 1), (0, 1)), constant_values=-1)
        self.age[-1, [i, j]] = self.age[[i, j], -1] = 0
        self.errors[[i, j]] *= 0.5
        self.errors = np.r_[self.errors, self.errors[i]]
        self.life = np.r_[self.life, 0]
        self.idle = np.r_[self.idle, 0]

    def train(self, signals, limit, lifetime=None):
        for x in signals:
            self.steps += 1
            dist = ((self.nodes - x) ** 2).sum(1)
            a, b = dist.argsort()[:2]
            self.errors[a] += dist[a]
            near = self.age[a] >= 0
            self.nodes[a] += 0.2 * (x - self.nodes[a])
            self.nodes[near] += self.neighbour * (x - self.nodes[near])
            self.age[a, near] += 1
            self.age[near, a] += 1
            self.age[self.age > self.max_age] = -1
            self.age[a, b] = self.age[b, a] = 0
            self.life += 1
            self.life[a] = 0
            self.life[b] -= 1
            self.idle += 1
            self.idle[[a, b]] = 0
            self.filter((self.age >= 0).any(1) if lifetime is None else self.life < lifetime)
            if self.steps % self.interval == 0 and len(self.nodes) < limit:
                self.insert()
            self.errors *= self.decay

    def rescale(self, signals):
        count, labels = connected_components(self.age >= 0, directed=False)
        assigned = labels[cdist(signals, self.nodes).argmin(1)]
        result = self.nodes.copy()
        for i in range(count):
            data = signals[assigned == i]
            if len(data) > 1 and (labels == i).sum() > 1:
                result[labels == i] = data.min(0) + normalize(result[labels == i]) * np.ptp(data, axis=0)
        return result
