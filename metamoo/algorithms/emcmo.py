"""Evolutionary multitasking for constrained optimization (Qiao et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO


def task_selection(pool, size, constrained):
    cv = np.array([a.cv for a in pool]) if constrained else None
    return strength_selection(pool, size, cv)


def transfer_score(parents, children, constrained):
    selected, _ = task_selection(parents + children, len(parents), constrained)
    survivors = set(selected.agents)
    return sum(p in survivors for p in parents) / len(parents) - sum(c in survivors for c in children) / len(
        children
    )


class EMCMO(CCMO):
    """Adapt whether parents or children are transferred to the other task."""

    def __init__(self, epoch, pop_size, *, warmup=0.2, **kwargs):
        super().__init__(epoch, pop_size, variation="ga", **kwargs)
        if not 0 <= warmup <= 1:
            raise ValueError("warmup must be a fraction")
        self.warmup = warmup

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.transfer_scores = []

    def evolve(self, epoch):
        n = self.pop_size
        populations = [self.pop, self.helper]
        scores = [self.primary_scores, self.helper_scores]
        adaptive = (epoch + 1) >= self.warmup * (self.epoch + 2)
        children = []
        for i, k in enumerate(((n + 1) // 2, n // 2)):
            children.append(self.breed(populations[i], scores[i] if adaptive else np.zeros(n), k))
        differences = []
        survivors = []
        for i in range(2):
            other = 1 - i
            donor = populations[other].agents
            migrants = children[other]
            if adaptive:
                score = transfer_score(donor, migrants, i == 0)
                differences.append(score)
                if score > 0:
                    migrants = [
                        donor[j].copy() for j in self.generator.choice(n, len(migrants), replace=False)
                    ]
            pool = populations[i].agents + children[i] + migrants
            survivors.append(task_selection(pool, n, i == 0))
        if adaptive:
            self.transfer_scores.append(differences)
        (self.pop, self.primary_scores), (self.helper, self.helper_scores) = survivors
