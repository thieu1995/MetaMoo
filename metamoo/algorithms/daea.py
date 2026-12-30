"""Duplication analysis for biobjective feature selection (Xu et al.)."""

from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair
from metamoo.core.space import BinaryVar
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import normalize


class DAEA(Optimizer):
    """Feature count and prediction error optimization on binary subsets."""

    def __init__(self, epoch, pop_size, **kwargs):
        super().__init__(**kwargs)
        self.epoch, self.pop_size = epoch, pop_size

    def initialization(self):
        if any(type(v) is not BinaryVar for v in self.problem.bounds):
            raise ValueError("DAEA requires binary variables")
        n, d = self.pop_size, self.problem.n_dims
        if d <= 3 * n:
            super().initialization()
        else:
            if self._default_repair:
                self.repairer = BoundRepair(self.problem.lb, self.problem.ub)
            masks = np.zeros((n, d))
            for row in masks:
                row[self.generator.choice(d, self.generator.integers(1, 3 * n + 1), replace=False)] = 1
            self.pop = Population(self.make_agents(masks))
        if self.problem.n_objs != 2:
            raise ValueError("DAEA needs exactly two objectives")

    def vary(self):
        x = self.pop.get_solutions().astype(bool)
        n, d = x.shape
        f = normalize(self.pop.get_costs())
        dist = cdist(f, f)
        np.fill_diagonal(dist, np.inf)
        order = dist.argsort(1)
        children = x.copy()
        rng = self.generator
        for i, row in enumerate(children):
            k = min(n - 1, max(4, int(np.ceil(0.2 * n)))) if rng.random() < 0.8 else n - 1
            partner = x[rng.choice(order[i, :k])]
            diff = np.flatnonzero(row != partner)
            if len(diff) > 1:
                row[rng.choice(diff, rng.integers(1, len(diff)), replace=False)] ^= True
            prob = 1 / (1 + np.where(row, row.sum(), d - row.sum())) if rng.random() < 0.2 else 1 / d
            row ^= rng.random(d) < prob
        return np.unique(children, axis=0).astype(float)

    def filter(self, pool):
        unique = list({tuple(a.solution): a for a in pool}.values())
        if len(unique) <= self.pop_size:
            fill = self.generator.choice(len(pool), self.pop_size - len(unique), replace=False)
            return unique + [pool[i] for i in fill]
        x = Population(unique).get_solutions()
        labels = np.unique([a.costs for a in unique], axis=0, return_inverse=True)[1].ravel()
        keep = np.ones(len(x), bool)
        for j in np.unique(labels):
            ids = np.flatnonzero(labels == j)
            if len(ids) < 2:
                continue
            size = x[ids].sum(1)
            d = cdist(x[ids], x[ids], "cityblock")
            np.fill_diagonal(d, np.inf)
            redundant = d.min(1) / (2 * np.maximum(size, 1)) < 0.8 - 0.6 * (size - 1) / max(1, x.shape[1] - 1)
            remove = self.generator.permutation(ids[redundant])[1:]
            keep[remove[: keep.sum() - self.pop_size]] = False
        return [unique[i] for i in np.flatnonzero(keep)]

    def evolve(self, epoch):
        pool = self.filter(self.pop.agents + self.make_agents(self.vary()))
        fronts = rank_agents(pool, self.pop_size)
        chosen = [pool[i] for front in fronts[:-1] for i in front]
        group = [pool[i] for i in fronts[-1]]
        density = calculate_crowding_distance(group)
        counts = Counter(a.objectives[0] for a in chosen)
        candidates = list(range(len(group)))
        while len(chosen) < self.pop_size:
            best = min(candidates, key=lambda j: (counts[group[j].objectives[0]], -density[j]))
            chosen.append(group[best])
            counts[group[best].objectives[0]] += 1
            candidates.remove(best)
        self.pop = Population(chosen)
