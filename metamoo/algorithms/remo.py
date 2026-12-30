"""Relation learning for expensive multiobjective optimization (Hao et al.)."""

import numpy as np
from scipy.special import softmax

from metamoo.algorithms._surrogate import unseen
from metamoo.algorithms.csea import CSEA, radar
from metamoo.core.prototype import Population
from metamoo.utils.network import DenseNetwork
from metamoo.utils.selection import unit


def partition(f, refs):
    x = f - f.min(0)
    directions = refs - f.min(0)
    bound = directions[np.dot(unit(x), unit(directions).T).argmax(1)]
    depth = np.sum(x * unit(bound), axis=1)
    radius = np.linalg.norm(bound, axis=1)
    gap = np.linalg.norm(x - depth[:, None] * unit(bound), axis=1)
    lo, hi = -20.0, 20.0
    for _ in range(10):
        penalty = (lo + hi) / 2
        good = depth + penalty * gap <= radius
        if 0.3 <= good.mean() <= 0.7:
            return good
        if good.mean() > 0.7:
            lo = penalty
        else:
            hi = penalty
    if good.all() or not good.any():
        good = np.argsort(np.argsort(depth + gap - radius, kind="stable")) < len(x) // 2
    return good


def relations(x, labels, rng):
    a, b = np.where(~np.eye(len(x), dtype=bool))
    outcomes = labels[a].astype(int) - labels[b].astype(int)
    groups = [rng.permutation(np.flatnonzero(outcomes == j)) for j in (-1, 0, 1)]
    take = np.concatenate([g[: len(groups[0])] for g in groups])
    return np.column_stack((x[a[take]], x[b[take]])), np.eye(3)[outcomes[take] + 1]


class REMO(CSEA):
    def __init__(self, *args, batch=4, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be positive")
        self.batch = batch

    def train_relations(self, x, good):
        data, y = relations(x, good, self.generator)
        d = x.shape[1]
        net = DenseNetwork([2 * d, 3 * d, 2 * d, d, 3], self.generator)
        for _ in range(self.training):
            ids = self.generator.choice(len(data), min(len(data), 128), replace=False)
            values = net.forward(data[ids])
            grad = (softmax(values[-1], axis=1) - y[ids]) / len(ids)
            net.update(net.backward(values, grad)[0])

        def score(z):
            result = np.zeros(len(z))
            for flag in (False, True):
                base = x[good == flag]
                a = np.repeat(z, len(base), axis=0)
                b = np.tile(base, (len(z), 1))

                def prob(i, j, k):
                    p = softmax(net.predict(np.column_stack((i, j))), axis=1)
                    return p[:, k].reshape(len(z), -1).mean(1)

                if flag:
                    result += 2 - prob(a, b, 0) - prob(b, a, 2)
                else:
                    result += prob(a, b, 2) + prob(b, a, 0)
            return result

        return score

    def evolve(self, epoch):
        ref = radar(self.pop.agents, self.references)
        good = partition(self.pop.get_costs(), ref.get_costs())
        lo = self.problem.lb
        width = self.problem.ub - lo

        def scale(z):
            return 2 * (z - lo) / np.where(width > 0, width, 1) - 1

        x = self.pop.get_solutions()
        score = self.train_relations(scale(x), good)
        for _ in range(self.inner):
            trials = self.vary(np.vstack((x, ref.get_solutions())), self.pop_size)
            x = trials[np.argsort(-score(scale(trials)))]
            if len(x) > self.references:
                x = x[: max(self.references, self.batch)]
        ids = unseen(x, Population(self.evaluated).get_solutions())
        self.evaluate_infill(x[ids[: self.batch]] if len(ids) else self.sample(1))
        self.pop = radar(self.evaluated, self.pop_size)
