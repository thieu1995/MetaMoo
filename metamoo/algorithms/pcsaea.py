"""Pairwise comparison surrogate-assisted evolution (Tian et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.utils.distance import shifted_distances
from metamoo.utils.selection import normalize, unit


def merit(costs, progress):
    f = normalize(costs)
    k = min(len(f) - 1, int(np.sqrt(len(f))))
    distance = np.sort(shifted_distances(f), axis=1)[:, k]
    better = distance[:, None] > distance
    raw = better.T @ better.sum(1)
    gap = 1 - np.dot(unit(f), unit(f).T)
    np.fill_diagonal(gap, np.inf)
    density = 4 / (2 + np.sort(gap, axis=1)[:, k - 1])
    return progress * normalize(raw) + (1 - progress) * density


def comparison(x, loss, spread):
    votes = np.sign(loss[None, :] - loss[:, None])

    def features(z):
        d = cdist(z, x, "sqeuclidean")
        return np.exp2(-(d - d.min(1, keepdims=True)) / spread**2)

    def score(a, b):
        left, right = features(a), features(b)
        result = (np.dot(left, votes) * right).sum(1)
        return result / np.maximum(1e-15, (np.dot(left, np.abs(votes)) * right).sum(1))

    return score


class PCSAEA(SurrogateOptimizer):
    def __init__(self, *args, delta=0.8, spread=0.1925, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.5 < delta <= 1 or not 0 < spread < np.inf:
            raise ValueError("delta must exceed .5 and spread must be positive")
        self.delta, self.spread = delta, spread

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        scores = merit(self.pop.get_costs(), epoch / self.epoch)
        n = len(x)
        order = scores.argsort()
        k = max(1, int(np.ceil(n / 4)))
        elite, poor = order[:k], order[-k:]
        lo = self.problem.lb
        width = self.problem.ub - lo

        def scale(z):
            return (z - lo) / np.where(width > 0, width, 1)

        predict = None
        if k >= 2:
            train, valid = [], []
            for group in (elite, poor):
                ids = self.generator.permutation(group)
                valid.append(ids[0])
                train.extend(ids[1:])
            vote = comparison(scale(x[train]), scores[train], self.spread)
            middle = order[n // 2]
            observed = vote(scale(x[valid]), scale(x[[middle]]))
            expected = np.sign(scores[middle] - scores[valid])
            agreement = np.mean(np.sign(observed) * expected)
            if abs(agreement) >= 2 * self.delta - 1:

                def predict(z):
                    refs = x[elite[np.arange(len(z)) % k]]
                    return np.sign(agreement) * vote(scale(z), scale(refs))

        trial = self.sample(1) if predict is None else self.maximize(predict, x[elite])
        self.evaluate_infill(trial)
        self.pop, _ = strength_selection(self.evaluated, self.pop_size)
