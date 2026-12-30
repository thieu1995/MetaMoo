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

        self.ideal = None
        self.update_ideal(self.pop.agents)

    def update_ideal(self, agents):
        feasible = [a.costs for a in agents if not a.cv]
        if feasible:
            best = np.min(feasible, axis=0)
            self.ideal = best if self.ideal is None else np.minimum(self.ideal, best)

    def mating(self):
        """Random mating on box problems. Prefer lower constraint violation otherwise."""
        n = len(self.pop.agents)
        if not self.problem.constrained:
            return self.pairs(n)
        a, b = self.pairs(2 * n)
        cv = self.pop.get_cv()
        return np.where(cv[a] <= cv[b], a, b).reshape(2, n)

    def survivors(self, pool, fronts):
        self.update_ideal(pool)
        return self.selector.do(pool, fronts, self.pop_size, self.ref_points, self.ideal)
