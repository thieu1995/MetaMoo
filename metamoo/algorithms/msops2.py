"""Multiple single-objective Pareto sampling II (Hughes)."""

import numpy as np

from metamoo.algorithms.maoeacss import angular_matrix, crowded_pair
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.selection import unit


def log_metrics(f, targets, power=100):
    origin = np.minimum(f.min(0), targets.min(0))
    span = np.maximum(f.max(0), targets.max(0)) - origin
    scale = np.where(span > 0, span, 1)
    x = np.maximum((f - origin) / scale, 1e-12)
    v = unit(np.maximum((targets - origin) / scale, 1e-12))
    w = unit(1 / v)
    minimax = np.column_stack([np.max(x * r, axis=1) for r in w])
    cosine = np.clip(np.dot(unit(x), v.T), 1e-15, 1)
    vads = np.log(np.linalg.norm(x, axis=1))[:, None] - power * np.log(cosine)
    return np.log(minimax), vads


def relative_score(logs):
    if len(logs) == 1:
        return np.zeros(1)
    best, second = np.partition(logs, 1, axis=0)[:2]
    return (logs - np.where(logs == best, second, best)).min(1)


class MSOPS2(GeneticOptimizer):
    """Automatically generated targets with two complementary scalarizations."""

    def __init__(self, epoch, pop_size, *, power=100, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < power < np.inf:
            raise ValueError("power must be positive and finite")
        self.power = power

    def post_initialization_hook(self):
        self.guides = []
        self.targets = np.empty((0, self.problem.n_objs))
        self.refresh(self.pop.agents)

    def refresh(self, agents):
        incoming = [a for a in agents if a.cv == 0]
        pool = self.guides + incoming
        if not any(a.cv == 0 for a in pool):
            self.guides = [min(pool + agents, key=lambda a: a.cv)]
            return
        pool = [a for a in pool if a.cv == 0]
        f, ids = np.unique([a.costs for a in pool], return_index=True, axis=0)
        w, _ = log_metrics(f, f, self.power)
        leader = np.flatnonzero(w.diagonal() <= w.min(0))
        if len(leader) > 10 * self.pop_size:
            leader = self.generator.choice(leader, 5 * self.pop_size, replace=False)
        self.guides = [pool[ids[i]] for i in leader]
        points = np.unique(np.vstack([self.targets] + [a.costs for a in incoming]), axis=0)
        d = angular_matrix(points - points.min(0))
        keep = np.arange(len(points))
        while len(keep) > self.pop_size:
            i, _ = crowded_pair(d[np.ix_(keep, keep)])
            keep = np.delete(keep, i)
        self.targets = points[keep]

    def evolve(self, epoch):
        children = []
        for parent in self.pop.agents:
            pair = self.generator.integers(len(self.guides), size=2)
            attr = "solution" if self.generator.random() < 0.5 else "costs"
            partner = min(
                (self.guides[i] for i in pair),
                key=lambda a: np.linalg.norm(getattr(a, attr) - getattr(parent, attr)),
            )
            children.append(self.offspring([parent, partner]))
        self.refresh(children)
        pool = Population(self.pop.agents + children)
        score = (np.maximum(pool.get_constraints(), 0) ** 2).sum(1)
        valid = pool.get_cv() == 0
        if valid.any():
            f = pool.get_costs()[valid]
            quality = relative_score(np.hstack(log_metrics(f, self.targets, self.power)))
            quality[f.argmin(0)] -= np.ptp(quality)
            score[valid] = quality
        self.pop = Population([pool.agents[i] for i in np.lexsort((score, ~valid))[: self.pop_size]])
