"""HypE hypervolume fitness estimation."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.volume import reference_margin


def hype_scores(x, ref, k, rng, samples):
    n, m = x.shape
    alpha = np.zeros(n + 1)
    j = np.arange(1, k)
    alpha[1 : k + 1] = np.r_[1.0, np.cumprod((k - j) / (n - j))] / np.arange(1, k + 1)
    lower = x.min(axis=0)
    scores = np.zeros(n)
    if (lower >= ref).any():
        return scores
    if m == 2:
        order = np.argsort(x[:, 0])
        widths = np.diff(np.minimum(ref[0], np.r_[x[order, 0], ref[0]]))
        for i in np.flatnonzero(widths):
            ids = order[: i + 1]
            ids = ids[np.argsort(x[ids, 1])]
            heights = np.diff(np.minimum(ref[1], np.r_[x[ids, 1], ref[1]]))
            weights = heights * alpha[1 : len(ids) + 1]
            scores[ids] += widths[i] * np.cumsum(weights[::-1])[::-1]
        return scores
    for start in range(0, samples, 1024):
        sites = rng.uniform(lower, ref, size=(min(1024, samples - start), m))
        hit = np.ones((n, len(sites)), bool)
        for col in range(m):
            hit &= x[:, col, None] <= sites[:, col]
        scores += (hit * alpha[hit.sum(axis=0)]).sum(axis=1)
    return scores * np.prod(ref - lower) / samples


class HypE(GeneticOptimizer):
    """Use shared hypervolume with order k for mating and deletion."""

    def __init__(self, epoch, pop_size, *, samples=10000, ref_point=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("samples must be positive")
        self.samples, self.ref_point = samples, ref_point

    def post_initialization_hook(self):
        self.ref = (
            reference_margin(self.pop.get_costs(), 0.2)
            if self.ref_point is None
            else np.asarray(self.ref_point, float)
        )
        if self.ref.shape != (self.problem.n_objs,) or not np.isfinite(self.ref).all():
            raise ValueError("Need one finite reference coordinate per objective")

    def score(self, x, k):
        return hype_scores(x, self.ref, k, self.generator, self.samples)

    def evolve(self, epoch):
        n = self.pop_size
        pairs = tournaments(self.generator, -self.score(self.pop.get_costs(), n), 2 * n).reshape(2, n)
        pool = self.pop.agents + self.children(*pairs)
        x = np.array([a.costs for a in pool])
        if self.ref_point is None:
            self.ref = np.maximum(self.ref, reference_margin(x, 0.2))
        fronts = rank_agents(pool, n)
        chosen = [i for f in fronts[:-1] for i in f]
        last = list(fronts[-1])
        while len(chosen) + len(last) > n:
            k = len(chosen) + len(last) - n
            last.pop(self.score(x[last], k).argmin())
        self.pop = Population([pool[j] for j in chosen + last])
