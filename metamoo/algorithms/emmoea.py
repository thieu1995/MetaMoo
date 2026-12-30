"""Expected improvement of a performance indicator (Qin et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging, expected_improvement
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize


def indicator(f):
    x = normalize(f)
    d = cdist(x, x)
    d[d == 0] = np.inf
    gap = d.min(1)
    return np.linalg.norm(x, axis=1) - np.where(np.isfinite(gap), gap, 0)


def associate(f, w, angular=False):
    z = normalize(f)
    d = angles(z, w)
    labels = d.argmin(1)
    score = d.min(1) if angular else np.linalg.norm(z, axis=1)
    return [np.where(labels == i, score, np.inf).argmin() for i in np.unique(labels)]


class EMMOEA(SurrogateOptimizer):
    """Alternate surrogate reference search and one indicator-guided true evaluation."""

    def __init__(self, epoch, pop_size, *, initial=100, inner=10, **kwargs):
        super().__init__(epoch, pop_size, initial=initial, inner=inner, **kwargs)

    def post_initialization_hook(self):
        self.w = simplex_design(self.problem.n_objs, self.pop_size)
        self.design = self.pop.get_solutions()

    def evolve(self, epoch):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        model = Kriging().fit(x, f)
        trials = self.design
        for _ in range(self.inner):
            pool = np.vstack((trials, self.vary(trials, len(trials))))
            trials = pool[associate(model.predict(pool), self.w)]
        scores = indicator(f)
        options = trials[unseen(trials, x)]
        if not len(options):
            options = pool[unseen(pool, x)]
        if not len(options):
            options = self.sample(1)
        mean, std = Kriging().fit(x, scores).predict(options, True)
        best = expected_improvement(mean, std, scores.min()).argmax()
        self.evaluate_infill(options[[best]])
        self.pop = Population(list(self.evaluated))
        ids = np.array(rank_agents(self.evaluated, 1)[0])
        selected = associate(self.pop.get_costs()[ids], self.w, True)
        self.design = np.unique(np.vstack((trials, self.pop.get_solutions()[ids[selected]])), axis=0)
