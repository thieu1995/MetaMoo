"""Robust constrained NSDE with decision variable classification (Du et al.)."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts


class CNSDEDVC(RankedGA):
    """Partition coordinates by local sensitivity before cooperative DE."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        anchors=4,
        probes=6,
        repeats=15,
        theta=0.001,
        eta=0.001,
        radius=0.05,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not all(isinstance(v, int) and v > 0 for v in (anchors, probes, repeats))
            or probes < 2
            or anchors > pop_size
        ):
            raise ValueError("anchors must fit the population, probes >= 2 and repeats >= 1")
        if not (0 <= radius <= 1 and 0 <= theta < np.inf and 0 <= eta < np.inf):
            raise ValueError("Invalid perturbation or tolerance")
        self.anchors, self.probes, self.repeats = anchors, probes, repeats
        self.theta, self.eta, self.radius = theta, eta, radius

    def probe(self, x, axis=None):
        y = np.repeat(x, self.probes, axis=0)
        if axis is None:
            y += self.generator.uniform(-1, 1, y.shape) * self.width
        else:
            y[:, axis] += self.generator.uniform(-1, 1, len(y)) * self.width[axis]
        return Population(self.make_agents(y)).get_costs().reshape(len(x), self.probes, -1)

    def post_initialization_hook(self):
        self.width = (self.problem.ub - self.problem.lb) * self.radius
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        counts = np.zeros(x.shape[1])
        for j in range(len(counts)):
            for _ in range(self.repeats):
                ids = self.generator.choice(len(x), self.anchors, replace=False)
                diff = np.abs(self.probe(x[ids], j) - f[ids, None, :]).sum(axis=2)
                counts[j] += diff.var(1, ddof=1).mean() < self.theta
        self.high = counts <= counts.mean()
        self.survive(self.pop, False)

    def survive(self, pool, robust):
        cv = pool.get_cv()
        f = pool.get_costs()
        if robust:
            drift = np.abs(self.probe(pool.get_solutions()).mean(1) - f).sum(1)
            cv += np.where(drift > self.eta, drift, 0)
        ranks, scores = scores_from_fronts(f, constrained_fronts(f, cv))
        keep = np.lexsort((-scores, ranks))[: self.pop_size]
        self.ranks, self.scores, self.cv = ranks[keep], scores[keep], cv[keep]
        self.pop = Population([pool.agents[i] for i in keep])

    def evolve(self, epoch):
        for mask, rounds, robust in [(self.high, 10, True), (~self.high, 2, False)]:
            if not mask.any():
                continue
            for _ in range(rounds):
                x = self.pop.get_solutions()
                a, b = self.generator.integers(len(x), size=(2, len(x)))
                de = np.where(self.generator.random(x.shape) < 0.9, x + 0.5 * (x[a] - x[b]), x)
                candidate = x[self.mating()[0]]
                candidate[:, mask] = self.mutator.batch(de)[:, mask]
                self.survive(Population(self.pop.agents + self.make_agents(candidate)), robust)
