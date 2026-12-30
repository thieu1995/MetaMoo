"""Push and pull search with MOEA/D-DE (Fan et al., 2019)."""

from collections import deque

import numpy as np

from metamoo.algorithms.moead_de import MOEADDE


class PPS(MOEADDE):
    """Use objective stabilization to switch from push to epsilon-constrained pull."""

    def __init__(self, *args, window=20, threshold=0.001, cutoff=0.9, alpha=0.95, tau=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(window, int) or window < 1 or not 0 < cutoff <= 1:
            raise ValueError("window must be positive and cutoff in (0,1]")
        if not (0 <= alpha <= 1 and 0 < tau <= 1 and np.isfinite(threshold) and threshold >= 0):
            raise ValueError("Invalid epsilon schedule")
        self.window, self.threshold, self.cutoff = window, threshold, cutoff
        self.alpha, self.tau = alpha, tau

    def update_archive(self, candidates):
        feasible = [a for a in candidates if not a.cv]
        if feasible:
            super().update_archive(feasible)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.stage = "push"
        self.epsilon = self.initial_epsilon = 0.0
        self.extents = deque(maxlen=self.window + 1)

    def pre_evolve_hook(self, epoch):
        self.extents.append(np.stack([self.ideal, self.costs.max(axis=0)]))
        deadline = self.cutoff * self.epoch
        if epoch >= deadline:
            self.stage = "pull"
            self.epsilon = 0.0
            return
        cv = self.pop.get_cv()
        if self.stage == "push" and len(self.extents) > self.window:
            past = self.extents[0]
            change = np.abs(self.extents[-1] - past) / np.maximum(np.abs(past), 1e-6)
            if change.max() <= self.threshold:
                self.stage = "pull"
                self.epsilon = self.initial_epsilon = cv.max()
        if self.stage == "pull":
            if np.mean(cv == 0) < self.alpha:
                self.epsilon *= 1 - self.tau
            else:
                self.epsilon = self.initial_epsilon * (1 - epoch / deadline) ** 2

    def replacements(self, child, indices):
        if self.stage == "push":
            return super().replacements(child, indices)
        old = np.array([self.pop.agents[j].cv for j in indices])
        comparable = ((old <= self.epsilon) & (child.cv <= self.epsilon)) | (old == child.cv)
        improves = self.scalarize(child.costs, indices) <= self.scalarize(self.costs[indices], indices)
        return indices[np.where(comparable, improves, child.cv < old)][: self.max_replacements]
