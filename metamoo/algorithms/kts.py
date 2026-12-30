"""Kriging search balancing objective quality and feasibility."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms._surrogate import unseen
from metamoo.algorithms.ibea import additive_epsilon
from metamoo.algorithms.kta2 import KTA2
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Agent, Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.kriging import Kriging
from metamoo.utils.selection import region_rounds


def correlation(f, cv, window):
    indicator = additive_epsilon(f)
    loss = np.exp(-20 * indicator / np.maximum(np.abs(indicator).max(0), 1e-12))
    np.fill_diagonal(loss, 0)
    quality = -1 / loss.sum(0)
    ids = quality.argsort()[:window]
    if np.ptp(quality[ids]) == 0 or np.ptp(cv[ids]) == 0:
        return 0.0
    return np.corrcoef(quality[ids], cv[ids])[0, 1]


class KTS(KTA2):
    def __init__(self, *args, window=20, thresholds=(-0.2, 0.6), **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(window, int) or window < 2 or not -1 <= thresholds[0] < thresholds[1] <= 1:
            raise ValueError("Invalid window or correlation thresholds")
        self.window, self.thresholds = window, thresholds

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.modes = []

    def propose(self, db):
        f, x, cv = db.get_costs(), db.get_solutions(), db.get_cv()
        rho = correlation(f, cv, self.window)
        lo, hi = self.thresholds
        cooperate = self.problem.constrained and (rho < lo or (rho < hi and self.generator.random() < 0.5))
        self.modes.append("cooperation" if cooperate else "objectives")
        model = Kriging().fit(x, f)
        if not cooperate:
            return self.search(model, x)
        constraints = Kriging().fit(x, db.get_constraints())
        pool = db.agents
        n = self.pop_size
        for _ in range(self.inner):
            trials = []
            for penalty in (None, Population(pool).get_cv()):
                parents, scores = strength_selection(pool, n, penalty)
                ids = tournaments(self.generator, scores, 2 * n).reshape(2, n)
                a, b = parents.get_solutions()[ids]
                trials.append(self.mutator.batch(self.crossover.batch(a, b)))
            z = np.vstack(trials)
            children = [Agent(a, b, c) for a, b, c in zip(z, model.predict(z), constraints.predict(z))]
            union = pool + children
            p, _ = strength_selection(union, n)
            q, _ = strength_selection(union, n, Population(union).get_cv())
            pool = list(dict.fromkeys(p.agents + q.agents))
        candidates = Population(pool + children)
        ids = unseen(candidates.get_solutions(), x)
        if not len(ids):
            return self.sample(1)
        g = candidates.get_costs()[ids]
        scores, _ = SPEA2.fitness(g, candidates.get_cv()[ids])
        gap = cdist(g, f[cv == cv.min()]).min(1)
        labels, _ = kmeans(g, self.batch, self.generator)
        pick = region_rounds(labels, np.floor(scores) + 1 / (2 + gap), len(np.unique(labels)))
        return candidates.get_solutions()[ids[pick]]
