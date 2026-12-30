"""Interactive r-dominance variant of NSGA-II."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, crowding_by_rank, peel, signs
from metamoo.utils.pareto import dominance_matrix


class RNSGA2(RankedGA):
    def __init__(self, *args, points=None, weights=None, delta=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= delta <= 1:
            raise ValueError("delta must be in [0, 1]")
        self.points, self.weights, self.delta = points, weights, delta

    def post_initialization_hook(self):
        m = self.problem.n_objs
        p = np.full((1, m), 0.5) if self.points is None else np.atleast_2d(np.asarray(self.points, float))
        if p.ndim != 2 or p.shape[1] != m or not len(p) or not np.isfinite(p).all():
            raise ValueError("Expected finite reference points in objective space")
        w = (
            np.ones_like(p)
            if self.weights is None
            else np.broadcast_to(np.asarray(self.weights, float), p.shape)
        )
        if not np.isfinite(w).all() or (w < 0).any() or (w.sum(axis=1) <= 0).any():
            raise ValueError("Expected nonnegative weights with positive row sums")
        self.targets = p * signs(self.problem)
        self.importance = w / w.sum(axis=1, keepdims=True)
        super().post_initialization_hook()

    def ranking(self, f, epoch):
        span = np.ptp(f, axis=0)
        rel = dominance_matrix(f)
        delta = 1 - (1 - self.delta) * (epoch + 1) / (self.epoch + 1)
        best = np.full(len(f), len(f))
        for point, w in zip(self.targets, self.importance):
            d = np.linalg.norm((f - point) * np.sqrt(w) / np.where(span > 0, span, 1), axis=1)
            margin = delta * np.ptp(d)
            ranks = peel(rel, lambda ids: ids[d[ids] <= d[ids].min() + margin])
            best = np.minimum(best, ranks)
        return crowding_by_rank(f, best)
