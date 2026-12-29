"""Interactive swarm with optional programmatic leader selection."""

import numpy as np

from metamoo.algorithms.mopso import MOPSO


class IMOPSO(MOPSO):
    """Use the Tk chooser by default or pass a callable returning selected agents."""

    def __init__(self, *args, leader_selector=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.leader_selector = leader_selector

    def choose_leaders(self):
        if self.leader_selector is None:
            from metamoo.core.interactive_selector import select_leaders_by_human_interaction

            return select_leaders_by_human_interaction(self.archive)
        return list(self.leader_selector(self.archive))

    def perturbation(self, velocity):
        span = self.problem.ub - self.problem.lb
        slow = np.abs(velocity) < 0.03 * span
        noise = np.zeros_like(velocity)
        noise[slow] = self.generator.normal(0, 0.08 - np.abs(velocity[slow]) / span[slow])
        return noise

    def update_personal_best(self, leaders, best, candidate):
        return min(leaders, key=lambda a: np.linalg.norm(a.solution - best.solution))
