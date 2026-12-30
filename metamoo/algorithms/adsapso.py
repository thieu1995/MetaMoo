"""Adaptive dropout for expensive high-dimensional problems."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import front_indices
from metamoo.utils.rbf import RBF


def ranked(f, size):
    order = []
    for group in front_indices(f, limit=size):
        distance = calculate_crowding_distance(f[group])
        order.extend(np.asarray(group)[np.argsort(-distance, kind="stable")])
    return np.asarray(order[:size])


def dropout(x, beta):
    n = min(50, len(x) // 2)
    gaps = np.abs(x[:n].mean(axis=0) - x[-n:].mean(axis=0))
    return np.argsort(-gaps, kind="stable")[: int(np.ceil(beta * x.shape[1]))]


class ADSAPSO(SurrogateOptimizer):
    def __init__(self, epoch, pop_size, *, initial=100, inner=100, batch=5, beta=0.5, **kwargs):
        super().__init__(epoch, pop_size, initial=initial, inner=inner, **kwargs)
        if (
            not 0 < beta <= 1
            or not isinstance(batch, int)
            or not 1 <= batch <= min(self.initial_size, pop_size, 200)
        ):
            raise ValueError("Invalid beta or batch size")
        self.beta, self.batch = beta, batch

    def search(self, x, f, model, lb, ub):
        p, pf = x.copy(), f.copy()
        v = np.zeros_like(x)
        for _ in range(self.inner):
            first = front_indices(pf, limit=1)[0]
            elite = ranked(pf, (len(first) + 9) // 10)
            g = p[self.generator.choice(elite, len(p))]
            r, s = self.generator.random((2, len(x), 1))
            v = 0.5 * v + r * (p - x) + s * (g - x)
            x = np.clip(x + v, lb, ub)
            f = model.predict(x)
            replace = np.any(f < pf, axis=1)
            p[replace], pf[replace] = x[replace], f[replace]
        if self.nfe_counter >= 0.75 * (self.initial_size + self.epoch * self.batch):
            mutation = PolynomialMutator(lb, ub)
            mutation.generator = self.generator
            x = mutation.batch(x)
            f = model.predict(x)
        return x[ranked(f, self.batch)]

    def evolve(self, epoch):
        data = Population(self.evaluated)
        f = data.get_costs()
        keep = ranked(f, min(200, len(f)))
        x, f = data.get_solutions()[keep], f[keep]
        self.active = dropout(x, self.beta)
        z = x[:, self.active]
        model = RBF().fit(z, f)
        points = x[: self.batch].copy()
        points[:, self.active] = self.search(
            z[: self.pop_size],
            f[: self.pop_size],
            model,
            self.problem.lb[self.active],
            self.problem.ub[self.active],
        )
        self.evaluate_infill(points)
        ids = ranked(Population(self.evaluated).get_costs(), min(self.pop_size, len(self.evaluated)))
        self.pop = Population([self.evaluated[i] for i in ids])
