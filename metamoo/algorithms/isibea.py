"""Interactive SIBEA with objective-space volume preferences."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, signs
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.volume import exclusive_contributions, hypervolume


class ISIBEA(RankedGA):
    def __init__(self, *args, point=None, choose=None, interactions=4, samples=10000, **kwargs):
        super().__init__(*args, **kwargs)
        if any(not isinstance(i, int) or i <= 0 for i in (interactions, samples)):
            raise ValueError("Positive samples and interactions required")
        self.point, self.choose, self.interactions, self.samples = point, choose, interactions, samples

    def post_initialization_hook(self):
        self.bonus = 0.0
        self.accepted = None
        self.scales = np.ones(self.problem.n_objs) if self.point is None else np.asarray(self.point, float)
        if (
            self.scales.shape != (self.problem.n_objs,)
            or not np.isfinite(self.scales).all()
            or np.any(self.scales <= 0)
        ):
            raise ValueError("Expected one positive scale per objective")
        self.period = int(np.ceil((self.epoch + 1) / self.interactions))
        super().post_initialization_hook()

    def interact(self):
        f = np.unique(Population(self.find_extreme_points(self.pop.agents)).get_costs(), axis=0)
        if self.choose is None:
            i = np.max((f - f.min(axis=0)) / self.scales, axis=1).argmin()
        else:
            i = self.choose(f * signs(self.problem))
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(f):
            raise ValueError("choose must return a valid front index")
        self.accepted = f[i]
        self.rejected = np.delete(f, i, axis=0)
        ref = f.max(axis=0) + 0.1
        if f.shape[1] <= 3:
            volume = hypervolume(self.rejected, ref)
        else:
            lower = f.min(axis=0)
            points = self.generator.uniform(lower, ref, size=(self.samples, len(ref)))
            covered = np.zeros(self.samples, bool)
            for row in self.rejected:
                covered |= np.all(row <= points, axis=1)
            volume = covered.mean() * np.prod(ref - lower)
        self.bonus = np.prod(ref - self.accepted) / volume if volume > 0 else 0.0

    def losses(self, x, ref):
        if not self.bonus:
            return exclusive_contributions(x, ref, self.generator, self.samples)
        combined = np.vstack((x, self.rejected))
        base = exclusive_contributions(combined, ref, self.generator, self.samples)[: len(x)]
        bonus = exclusive_contributions(x, np.minimum(ref, self.accepted), self.generator, self.samples)
        return base + self.bonus * bonus

    def ranking(self, f, epoch):
        ranks = np.empty(len(f), int)
        scores = np.empty(len(f))
        ref = f.max(axis=0) + 0.1
        for i, front in enumerate(front_indices(f)):
            ranks[front] = i
            scores[front] = self.losses(f[front], ref)
        return ranks, scores

    def evolve(self, epoch):
        if epoch % self.period == 0:
            self.interact()
        super().evolve(epoch)
