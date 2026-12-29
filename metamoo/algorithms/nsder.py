"""NSDE-R, Reddy and Dulikravich (2019)."""

from metamoo.algorithms.nsde import NSDE
from metamoo.core.selector import Nsga3Selector
from metamoo.utils.ref_point import reference_directions


class NSDER(NSDE):
    """Differential evolution with reference-direction niching."""

    selector_type = Nsga3Selector

    def __init__(self, epoch, pop_size, scale=0.5, cr=0.7, n_divisions=None, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, scale, cr, **kwargs)
        self.n_divisions = n_divisions
        self.ref_dirs = ref_dirs

    def post_initialization_hook(self):
        self.ref_points = reference_directions(
            self.problem.n_objs, self.n_divisions, self.ref_dirs, self.pop_size
        )

    def survivors(self, pool, fronts):
        return self.selector.do(pool, fronts, self.pop_size, self.ref_points)
