"""Multiple classifiers on decomposition neighborhoods (Sonoda and Nakata)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.margin import margin
from metamoo.utils.ref_point import simplex_design


def nominations(costs, ideal, weights):
    selected = np.zeros(len(costs), bool)
    for w in weights:
        loss = ((costs - ideal) * w).max(1)
        selected[np.where(selected, np.inf, loss).argmin()] = True
    return selected


class MCEAD(SurrogateOptimizer):
    def __init__(self, epoch, pop_size, *, inner=10, delta=0.9, replacements=2, **kwargs):
        super().__init__(epoch, pop_size, inner=inner, **kwargs)
        if (
            self.initial_size != pop_size
            or not 0 <= delta <= 1
            or not isinstance(replacements, int)
            or replacements < 1
        ):
            raise ValueError("Need one design per weight, a probability and a positive replacement limit")
        self.delta, self.replacements = delta, replacements

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.neighbors = cdist(self.weights, self.weights).argsort(1)[
            :, : max(2, int(np.ceil(self.pop_size / 10)))
        ]
        self.ideal = self.pop.get_costs().min(0)

    def evolve(self, epoch):
        rng = self.generator
        lo, hi = self.problem.lb, self.problem.ub
        width = np.where(hi > lo, hi - lo, 1)
        for i, near in enumerate(self.neighbors):
            db = Population(self.evaluated)
            labels = nominations(db.get_costs(), self.ideal, self.weights[near])
            predict = margin((db.get_solutions() - lo) / width, labels)
            ids = rng.permutation(near if rng.random() < self.delta else np.arange(self.pop_size))
            x = self.pop.get_solutions()
            a, b = np.array([rng.choice(ids, 2, replace=False) for _ in range(self.inner)]).T
            z = self.mutator.batch(np.clip(x[i] + 0.5 * (x[a] - x[b]), lo, hi))
            score = predict((z - lo) / width)
            pos = np.flatnonzero(score > 0)
            j = pos[0] if len(pos) else score.argmax()
            kid = self.evaluate_infill(z[j : j + 1])[0]
            self.ideal = np.minimum(self.ideal, kid.costs)
            old = ((self.pop.get_costs()[ids] - self.ideal) * self.weights[ids]).max(1)
            new = ((kid.costs - self.ideal) * self.weights[ids]).max(1)
            for index in ids[new <= old][: self.replacements]:
                self.pop.agents[index] = kid
