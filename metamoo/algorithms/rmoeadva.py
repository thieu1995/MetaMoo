"""Dominance robustness by decision variable assortment (Liu et al.)."""

import numpy as np

from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.cnsdedvc import CNSDEDVC
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts, front_indices
from metamoo.utils.selection import normalize


def local_ranks(samples):
    ranks = np.empty(samples.shape[:2])
    for i, f in enumerate(samples):
        for r, ids in enumerate(front_indices(f)):
            ranks[i, ids] = r
    return ranks


class RMOEADVA(CNSDEDVC):
    """Use separate nominal and robustness-aware variation passes."""

    def __init__(self, epoch, pop_size, *, anchors=None, probes=10, radius=0.05, theta=0.3, **kwargs):
        super().__init__(
            epoch,
            pop_size,
            anchors=min(50, pop_size) if anchors is None else anchors,
            probes=probes,
            radius=radius,
            theta=theta,
            **kwargs,
        )

    def post_initialization_hook(self):
        self.width = (self.problem.ub - self.problem.lb) * self.radius
        x = self.pop.get_solutions()
        spread = []
        for j in range(x.shape[1]):
            ids = self.generator.choice(self.pop_size, self.anchors, replace=False)
            spread.append(local_ranks(self.probe(x[ids], j)).std(1, ddof=1))
        values = np.array(spread)
        self.high = ((values - values.min()) / (np.ptp(values) or 1)).mean(1) > self.theta
        self.survive(self.pop, False)

    def survive(self, pool, robust):
        f, cv = pool.get_costs(), pool.get_cv()
        if robust:
            penalty = normalize(local_ranks(self.probe(pool.get_solutions())).mean(1, keepdims=True)).ravel()
            f = f + 1 / (1 - penalty[:, None] + 1e-6)
        ranks, scores = scores_from_fronts(f, constrained_fronts(f, cv))
        if robust:
            scores = -penalty
        keep = np.lexsort((-scores, ranks))[: self.pop_size]
        self.ranks, self.scores, self.cv = ranks[keep], scores[keep], cv[keep]
        self.pop = Population([pool.agents[j] for j in keep])

    def evolve(self, epoch):
        for mask, robust in [(~self.high, False), (self.high, True)]:
            if not mask.any():
                continue
            x = self.pop.get_solutions()
            a, b = self.pairs(self.pop_size)
            y = x[self.mating()[0]]
            y[:, mask] = self.mutator.batch(self.crossover.batch(x[a], x[b]))[:, mask]
            self.survive(Population(self.pop.agents + self.make_agents(y)), robust)
