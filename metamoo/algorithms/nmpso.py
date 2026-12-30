"""Many-objective PSO with balanceable fitness estimation."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import shifted_distances
from metamoo.utils.selection import normalize


def balanced_fitness(f, rng):
    if len(f) == 1:
        return np.ones(1)
    d = shifted_distances(f)
    np.fill_diagonal(d, np.inf)
    density = normalize(d.min(axis=1))
    convergence = 1 - np.linalg.norm(f, axis=1)
    axial = f.mean(axis=1)
    radial = np.linalg.norm(f - axial[:, None], axis=1)
    good = convergence > convergence.mean()
    near = axial <= axial.mean()
    sparse = density > density.mean()
    exterior = near & (radial > radial.mean())
    # Choose density and proximity weights for each geometric region.
    a = np.where(good, np.where(near, 1.0, np.where(sparse, 0.9, 0.6)), np.where(exterior | sparse, 1.0, 0.2))
    b = np.where(good | exterior, 1.0, 0.2)
    for weights, mask in [
        (a, ~sparse & ((good & near) | (~good & exterior))),
        (b, ~sparse & ~good & exterior),
    ]:
        weights[mask] = rng.uniform(0.8, 1.1, mask.sum())
    return a * density + b * convergence


class NMPSO(GeneticOptimizer):
    def post_initialization_hook(self):
        self.velocities = np.zeros_like(self.pop.get_solutions(), dtype=float)
        self.memory = self.pop.copy()
        self.archive = self.find_extreme_points(self.pop.agents)
        self.update_archive([])

    def update_archive(self, candidates):
        old = Population(self.archive).get_costs()
        pool = self.archive + list(candidates)
        span = np.ptp(old, axis=0)
        f = (Population(pool).get_costs() - old.min(axis=0)) / np.where(span > 0, span, 1)
        keep = list(range(len(old)))
        for i in range(len(old), len(pool)):
            if any(self.dominates(pool[j], pool[i]) for j in keep):
                continue
            keep = [j for j in keep if not self.dominates(pool[i], pool[j])] + [i]
            if len(keep) > self.pop_size:
                keep.pop(balanced_fitness(f[keep], self.generator).argmin())
        order = np.argsort(-balanced_fitness(f[keep], self.generator), kind="stable")
        self.archive = [pool[keep[i]] for i in order]

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        p = self.memory.get_solutions()
        top = (len(self.archive) + 9) // 10
        g = Population(self.archive).get_solutions()[self.generator.integers(top, size=len(x))]
        w = self.generator.uniform(0.1, 0.5, (len(x), 1))
        a, b, c = self.generator.random((3, len(x), 1)) * self.generator.uniform(1.5, 2.5, (3, len(x), 1))
        self.velocities = w * self.velocities + a * (p - x) + b * (g - x) + c * (g - p)
        children = self.make_agents(x + self.velocities)
        for i, (old, new) in enumerate(zip(self.memory.agents, children)):
            if not self.dominates(old, new) and (old.cv > new.cv or np.any(new.costs < old.costs)):
                self.memory.agents[i] = new
        self.pop = Population(children)
        self.update_archive(children)
        mates = self.generator.integers((len(self.archive) + 1) // 2, size=len(self.archive))
        self.update_archive([self.offspring([a, self.archive[j]]) for a, j in zip(self.archive, mates)])
