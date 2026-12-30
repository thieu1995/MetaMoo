"""Line subspace surrogates (Si et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.cpsmoea import ordered
from metamoo.algorithms.nsga3 import NSGA3
from metamoo.core.problem import Problem
from metamoo.core.prototype import Population
from metamoo.core.space import FloatVar
from metamoo.utils.cma import GaussianStrategy
from metamoo.utils.kriging import Kriging
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize


class Line:
    def __init__(self, a, b, x, fitness):
        self.origin = a
        delta = b - a
        if np.linalg.norm(delta) < 1e-10:
            delta = 0.5 - a
            if not np.any(delta):
                delta[0] = 1
        self.direction = delta / np.linalg.norm(delta)
        use = self.direction != 0
        bounds = (np.array([[0.0], [1.0]]) - a[use]) / self.direction[use]
        self.lo = bounds.min(0).max()
        self.hi = bounds.max(0).min()
        t = (x - a) @ self.direction
        gap = np.linalg.norm(x - self.expand(t), axis=1)
        ids = gap.argsort()[:10]
        self.model = Kriging().fit(t[ids, None], fitness[ids])

    def expand(self, t):
        return self.origin + t[:, None] * self.direction

    def position(self, u):
        return self.lo + (self.hi - self.lo) * u


def line_search(lines, n, steps, rng):
    def evaluate(u):
        return np.column_stack([line.model.predict(line.position(v)[:, None]) for line, v in zip(lines, u.T)])

    k = len(lines)
    task = Problem(
        FloatVar(np.zeros(k), np.ones(k)),
        n_objs=k,
        objectives=lambda v: evaluate(v[None, :])[0],
        objectives_batch=evaluate,
    )
    solver = NSGA3(steps, n, seed=int(rng.integers(2**32)))
    solver.solve(task)
    u = Population(solver.best_front).get_solutions()
    probes = []
    for line, v in zip(lines, u.T):
        t = line.position(v)
        mu, std = line.model.predict(t[:, None], True)
        probes.extend(zip((mu - std).ravel(), line.expand(t)))
    return [row for _, row in sorted(probes, key=lambda p: p[0])]


class MOL2SMEA(SurrogateOptimizer):
    def __init__(self, *args, lines=8, sectors=5, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(i, int) and i >= 2 for i in (lines, sectors)):
            raise ValueError("lines and sectors must both be at least two")
        self.lines, self.sectors = lines, sectors

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.sectors)
        self.strategies = [
            GaussianStrategy(np.full(self.problem.n_dims, 0.5), 2 * self.lines, 0.25) for _ in self.weights
        ]

    def evolve(self, epoch):
        db = Population(self.evaluated)
        lower = self.problem.lb
        width = self.problem.ub - lower
        x = (db.get_solutions() - lower) / np.where(width > 0, width, 1)
        f = normalize(db.get_costs())
        phi = angles(f, self.weights)
        proposals = []
        for j, strategy in enumerate(self.strategies):
            ids = phi[:, j].argsort()[: max(2 * x.shape[1], 30)]
            fit = (f[ids] * self.weights[j]).max(1)
            samples = np.clip(strategy.sample(self.generator), 0, 1)
            lines = [Line(a, b, x[ids], fit) for a, b in zip(samples[::2], samples[1::2])]
            z = np.clip(line_search(lines, self.pop_size, self.inner, self.generator), 0, 1)
            fresh = np.flatnonzero(cdist(z, x).min(1) > 1e-6)
            if len(fresh):
                proposals.append(lower + width * z[fresh[0]])
            elite = x[ids[fit.argsort()]]
            if strategy.update(np.resize(elite, (self.lines, x.shape[1]))):
                self.strategies[j] = GaussianStrategy(elite[0], 2 * self.lines, 0.25)
        if proposals:
            z = np.array(proposals)
            proposals = z[unseen(z, db.get_solutions())]
        self.evaluate_infill(proposals if len(proposals) else self.sample(1))
        self.pop = Population(ordered(self.evaluated)[: self.pop_size])
