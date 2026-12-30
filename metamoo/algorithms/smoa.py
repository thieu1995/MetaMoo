"""Supervised multi-objective optimization (Takagi et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.rbf import RBF
from metamoo.utils.ref_point import simplex_design


def fill_gaps(observed, predicted, n):
    d = cdist(predicted, observed).min(1)
    ids = []
    for _ in range(n):
        i = d.argmax()
        ids.append(i)
        d = np.minimum(d, cdist(predicted, predicted[[i]]).ravel())
        d[i] = -np.inf
    return ids


class SMOA(SurrogateOptimizer):
    """Fit a radial map to the training set and sample a batch of uncovered directions."""

    @property
    def batch_size(self):
        return self.pop_size

    def __init__(self, epoch, pop_size, *, designs=None, directions=201, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.designs = None if designs is None else np.asarray(designs, float)
        if self.designs is not None and (
            self.designs.ndim != 2 or len(self.designs) < 2 or not np.isfinite(self.designs).all()
        ):
            raise ValueError("Provide at least two finite design rows")
        if not isinstance(directions, int) or directions < self.batch_size:
            raise ValueError("Need at least one direction per new design")
        self.directions = directions

    def initialization(self):
        if self.designs is not None and self.designs.shape[1] != len(self.problem.lb):
            raise ValueError("One column per decision variable is required")
        x = self.sample(self.initial_size) if self.designs is None else self.designs.copy()
        self.pop = Population(self.make_agents(np.clip(x, self.problem.lb, self.problem.ub)))
        self.rays = simplex_design(self.problem.n_objs, self.directions)

    def evolve(self, epoch):
        f = self.pop.get_costs()
        f = f - np.minimum(0, f.min(0))
        y = f.sum(1, keepdims=True)
        x = np.divide(f, y, out=np.full_like(f, 1 / f.shape[1]), where=y > 0)
        estimate = RBF().fit(x, np.column_stack((y, self.pop.get_solutions()))).predict(self.rays)
        pred = self.rays * np.maximum(estimate[:, 0:1], 0)
        ids = fill_gaps(f, pred, self.batch_size)
        new = np.clip(estimate[ids, 1:], self.problem.lb, self.problem.ub)
        self.pop = Population(self.pop.agents + self.make_agents(new))
