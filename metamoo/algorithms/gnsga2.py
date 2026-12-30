"""NSGA-II with g-dominance."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts, signs
from metamoo.utils.pareto import front_indices


class GNSGA2(RankedGA):
    def __init__(self, *args, point=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.point = point

    def post_initialization_hook(self):
        point = np.full(self.problem.n_objs, 0.5) if self.point is None else np.asarray(self.point, float)
        if point.shape != (self.problem.n_objs,) or not np.isfinite(point).all():
            raise ValueError("Expected one finite aspiration per objective")
        self.target = point * signs(self.problem)
        super().post_initialization_hook()

    def ranking(self, f, epoch):
        preferred = np.all(f <= self.target, axis=1) | np.all(f >= self.target, axis=1)
        fronts = []
        for mask in (preferred, ~preferred):
            idx = np.flatnonzero(mask)
            fronts.extend(idx[g] for g in front_indices(f[idx]))
        return scores_from_fronts(f, fronts)
