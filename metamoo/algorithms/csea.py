"""Classification surrogate with radar-grid selection (Pan et al.)."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.network import DenseNetwork
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import normalize


def radar(agents, k):
    k = min(k, len(agents))
    fronts = rank_agents(agents, k)
    pool = [agents[i] for group in fronts for i in group]
    f = normalize(Population(pool).get_costs())
    m = f.shape[1]
    theta = 2 * np.pi * np.arange(m) / m
    xy = f @ np.column_stack((np.cos(theta), np.sin(theta))) / np.maximum(f.sum(1, keepdims=True), 1e-12)
    d = int(np.ceil(np.sqrt(k)))
    cells = np.minimum((normalize(xy) * d).astype(int), d - 1)
    labels = cells[:, 0] * d + cells[:, 1]
    keep = list(range(len(pool) - len(fronts[-1])))
    center = int(f.std(1).argmin())
    if center not in keep:
        keep.append(center)
    score = 0.1 * m * f.sum(1) / max(f.sum(1).max(), 1e-12)
    while len(keep) < k:
        ids = np.setdiff1d(np.arange(len(pool)), keep)
        counts = np.bincount(labels[keep], minlength=d * d)[labels[ids]]
        gap = cdist(xy[ids], xy[keep]).min(1) / 2
        keep.append(ids[np.lexsort((score[ids] - gap, counts))[0]])
    return Population([pool[i] for i in keep])


def labels(f, refs):
    return ~np.all(f[:, None, :] > refs, axis=2).any(1)


class CSEA(SurrogateOptimizer):
    def __init__(self, *args, references=6, training=80, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (references, training)):
            raise ValueError("references and training must be positive integers")
        self.references, self.training = references, training

    def classifier(self, x, y):
        groups = [self.generator.permutation(np.flatnonzero(y == i)) for i in (False, True)]
        if min(map(len, groups)) < 2:
            return None
        valid = np.concatenate([g[: max(1, len(g) // 4)] for g in groups])
        train = np.setdiff1d(np.arange(len(y)), valid)
        mu = x[train].mean(0)
        scale = np.maximum(x[train].std(0), 1e-10)

        def encode(a):
            return (a - mu) / scale

        net = DenseNetwork([x.shape[1], 2 * x.shape[1], 1], self.generator)
        for _ in range(self.training):
            values = net.forward(encode(x[train]))
            grad = (expit(values[-1]) - y[train, None]) / len(train)
            net.update(net.backward(values, grad)[0])

        def predict(a):
            return expit(net.predict(encode(a)).ravel())

        prob = predict(x[valid])
        pos = y[valid]
        e0 = 1 - prob[pos].mean()
        e1 = prob[~pos].mean()
        threshold = min(y.mean(), 1 - y.mean()) / 2
        if e0 < 0.4 or (e1 < threshold and e0 < 1 - threshold):
            return predict
        if e1 > 1 - threshold:
            return lambda a: 1 - predict(a)
        return None

    def evolve(self, epoch):
        ref = radar(self.pop.agents, self.references)
        target = labels(self.pop.get_costs(), ref.get_costs())
        score = self.classifier(self.pop.get_solutions(), target)
        points = self.sample(1) if score is None else self.maximize(score, ref.get_solutions())
        self.evaluate_infill(points)
        self.pop = radar(self.evaluated, self.pop_size)
