from metamoo.algorithms.nsga1 import NSGA1
from metamoo.core.selector import Nsga3Selector
from metamoo.utils.ref_point import generate_reference_points


class NSGA3(NSGA1):
    """Many-objective selection using simplex reference directions."""

    selector_type = Nsga3Selector

    def __init__(
        self,
        epoch,
        pop_size,
        crossover=None,
        mutator=None,
        n_divisions=10,
        seed=None,
        repairer=None,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, crossover, mutator, seed, repairer, **kwargs)
        self.n_divisions = n_divisions

    def post_initialization_hook(self):
        self.ref_points = generate_reference_points(self.problem.n_objs, self.n_divisions)

    def survivors(self, pool, fronts):
        return self.selector.do(pool, fronts, self.pop_size, self.ref_points)
