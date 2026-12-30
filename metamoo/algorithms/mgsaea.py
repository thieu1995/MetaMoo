"""Multigranularity surrogates for expensive constraints."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.core.prototype import Agent, Population
from metamoo.utils.kriging import Kriging


def targets(f, g, active):
    positive = np.maximum(g, 0)
    use = positive.max(0) > 0
    if not active or not use.any():
        return "objectives", f
    residual = positive[:, use] / positive[:, use].max(0)
    if use.all():
        return "aggregate", np.column_stack((f, residual.sum(1)))
    return "individual", np.column_stack((f, residual))


def select(pool, n, mode):
    f = Population(pool).get_costs()
    cv = Population(pool).get_cv()
    if mode == "individual":
        f = np.column_stack((f, cv))
    return strength_selection(pool, n, cv if mode == "aggregate" else None, f)


class MGSAEA(SurrogateOptimizer):
    def __init__(self, *args, gap=20, tolerance=1e-3, batch=5, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            not isinstance(gap, int)
            or gap < 1
            or not 0 <= tolerance < np.inf
            or not isinstance(batch, int)
            or batch < 1
        ):
            raise ValueError("Use positive gap and batch and nonnegative tolerance")
        self.gap, self.tolerance, self.batch = gap, tolerance, batch

    def post_initialization_hook(self):
        self.ideals = []
        self.modes = []
        self.active = False

    def evolve(self, epoch):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        n, m = len(x), f.shape[1]
        self.ideals.append(f.min(0))
        if len(self.ideals) > self.gap:
            old = self.ideals[-self.gap - 1]
            change = np.abs(old - self.ideals[-1]) / np.maximum(np.abs(old), 1e-6)
            self.active |= bool(change.max() <= self.tolerance)
        mode, y = targets(f, self.pop.get_constraints(), self.active)
        self.modes.append(mode)
        model = Kriging().fit(x, y)
        pool = [Agent(a, b[:m], b[m:]) for a, b in zip(x, y)]
        for _ in range(self.inner):
            parents, scores = select(pool, n, mode)
            ids = tournaments(self.generator, scores, 2 * n).reshape(2, n)
            a, b = parents.get_solutions()[ids]
            trials = self.mutator.batch(self.crossover.batch(a, b))
            pool = parents.agents + [Agent(a, b[:m], b[m:]) for a, b in zip(trials, model.predict(trials))]
        ids = unseen(Population(pool).get_solutions(), Population(self.evaluated).get_solutions())
        count = min(self.batch, n)
        if len(ids):
            best, _ = select([pool[i] for i in ids], count, mode)
            points = best.get_solutions()
        else:
            points = self.sample(1)
        kids = self.evaluate_infill(points)
        old = select(self.pop.agents, n - len(kids), mode)[0].agents if len(kids) < n else []
        self.pop = Population(old + kids)
