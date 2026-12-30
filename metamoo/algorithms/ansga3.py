"""Adaptive NSGA-III (Jain and Deb, 2014)."""

import numpy as np
from scipy.spatial.distance import pdist

from metamoo.algorithms.nsga3 import NSGA3
from metamoo.utils.ref_point import associate_with_reference_points, normalized_intercepts


class ANSGA3(NSGA3):
    """Grow a centered simplex around multiply occupied directions."""

    def __init__(self, *args, interval=None, **kwargs):
        super().__init__(*args, **kwargs)
        if interval is not None and (not np.isfinite(interval) or interval <= 0):
            raise ValueError("interval must be finite and positive")
        self.interval = interval

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.original_count = len(self.ref_points)
        if self.interval is None:
            spacing = pdist(self.ref_points)
            if not len(spacing) or spacing.min() < 1e-12:
                raise ValueError("Provide distinct reference directions or specify interval")
            self.step = spacing.min() / np.sqrt(2)
        else:
            self.step = self.interval

    def adapt(self, values):
        directions = self.ref_points
        m = directions.shape[1]
        offsets = (np.eye(m) - 1 / m) * self.step
        expanded = set()
        known = {tuple(row) for row in directions.round(12)}
        while True:
            labels, _ = associate_with_reference_points(values, directions)
            count = np.bincount(labels, minlength=len(directions))
            additions = []
            for i in np.flatnonzero(count >= 2):
                if i in expanded:
                    continue
                expanded.add(i)
                for row in directions[i] + offsets:
                    if row.min() < -1e-12:
                        continue
                    key = tuple(row.round(12))
                    if key not in known:
                        known.add(key)
                        additions.append(np.maximum(row, 0))
            if not additions:
                keep = count > 0
                keep[: self.original_count] = True
                self.ref_points = directions[keep]
                return
            directions = np.vstack((directions, additions))

    def post_evolve_hook(self, epoch):
        self.adapt(normalized_intercepts(self.pop.get_costs(), self.ideal))
