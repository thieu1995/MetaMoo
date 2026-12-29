import numpy as np

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.core.selector import Nsga3Selector
from metamoo.utils.ref_point import reference_directions


class NSGA3(NSGA1):
    """Many-objective selection using simplex reference directions."""

    selector_type = Nsga3Selector

    def __init__(
        self,
        epoch,
        pop_size,
        crossover=None,
        mutator=None,
        n_divisions=None,
        seed=None,
        repairer=None,
        ref_dirs=None,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, crossover, mutator, seed, repairer, **kwargs)
        self.n_divisions = n_divisions
        self.ref_dirs = ref_dirs

    def post_initialization_hook(self):
        self.ref_points = reference_directions(
            self.problem.n_objs, self.n_divisions, self.ref_dirs, self.pop_size
        )

    def mating(self):
        """Prefer lower Pareto rank, leaving diversity selection to reference niching."""
        fronts = self.fronts_indexes or self.non_dominated_sorting(self.pop.agents)[0]
        rank = np.empty(self.pop_size, int)
        for k, front in enumerate(fronts):
            rank[front] = k
        a, b = self.pairs(2 * self.pop_size)
        return np.where(rank[a] <= rank[b], a, b).reshape(2, self.pop_size)

    def survivors(self, pool, fronts):
        return self.selector.do(pool, fronts, self.pop_size, self.ref_points)
