"""Large-scale many-objective evolutionary algorithm (Zhang et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import angles, normalize


def convergence(pool):
    total = Population(pool).get_costs().sum(1)
    result = total.copy()
    for r, row in enumerate(rank_agents(pool)):
        result[row] += r * np.ptp(total)
    return result


def distribute(pool, n, rng):
    fronts = rank_agents(pool, n)
    keep = [i for row in fronts[:-1] for i in row]
    x = normalize(np.array([pool[i].costs for i in fronts[-1]]))
    size = n - len(keep)
    ids = list(np.unique(x.argmax(0)))
    if len(ids) > size:
        ids = list(rng.choice(ids, size, replace=False))
    d = angles(x, x)
    while len(ids) < size:
        gap = d[:, ids].min(1)
        gap[ids] = -1
        ids.append(gap.argmax())
    return Population([pool[i] for i in keep] + [pool[fronts[-1][i]] for i in ids])


class LMEA(GeneticOptimizer):
    """Classify response curves, group interactions and alternate focused variation."""

    def __init__(
        self, epoch, pop_size, *, samples=5, probes=50, checks=5, rounds=10, variation="ga", **kwargs
    ):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not all(isinstance(k, int) and k > 0 for k in (samples, probes, checks, rounds))
            or probes < 2
            or variation not in ("ga", "de")
        ):
            raise ValueError("Use positive counts, probes >= 2 and ga or de variation")
        self.samples, self.probes, self.checks, self.rounds, self.variation = (
            samples,
            probes,
            checks,
            rounds,
            variation,
        )

    def classify(self):
        front = self.pop.get_costs()[rank_agents(self.pop.agents, 1)[0]]
        scale = np.ptp(front, axis=0)
        if not scale.all():
            scale = np.ones_like(scale)
        p = self.problem
        start = self.pop.get_solutions()[self.generator.integers(self.pop_size, size=self.samples)]
        angle = np.empty((p.n_dims, self.samples))
        error = np.empty_like(angle)
        for j in range(p.n_dims):
            x = np.repeat(start, self.probes, axis=0)
            x[:, j] = self.generator.uniform(p.lb[j], p.ub[j], len(x))
            y = Population(self.make_agents(x)).get_costs().reshape(self.samples, self.probes, -1) / scale
            _, s, v = np.linalg.svd(y - y.mean(1, keepdims=True), full_matrices=False)
            error[j] = np.linalg.norm(s[:, 1:], axis=1)
            angle[j] = np.arcsin(np.clip(abs(v[:, 0].sum(1)) / np.sqrt(p.n_objs), 0, 1))
        labels, _ = kmeans(angle, 2, self.generator)
        linear = error.mean(1) < 0.01
        if len(np.unique(labels[linear])) == 2:
            winner = max([0, 1], key=lambda i: angle[linear & (labels == i)].mean())
            linear &= labels == winner
        return np.flatnonzero(~linear), np.flatnonzero(linear)

    def interacts(self, u, v):
        for _ in range(self.checks):
            a = self.pop.agents[self.generator.integers(self.pop_size)]
            x = np.tile(a.solution, (3, 1))
            x[[0, 2], u] = self.generator.uniform(self.problem.lb[u], self.problem.ub[u])
            x[[1, 2], v] = self.generator.uniform(self.problem.lb[v], self.problem.ub[v])
            one, two, both = Population(self.make_agents(x)).get_costs()
            if np.any((one - a.costs) * (both - two) < 0):
                return True
        return False

    def post_initialization_hook(self):
        self.positions, distance = self.classify()
        self.groups = []
        for i in distance:
            merged = [i]
            isolated = []
            for g in self.groups:
                if any(self.interacts(i, j) for j in g):
                    merged += g
                else:
                    isolated.append(g)
            self.groups = isolated + [merged]

    def improve(self, group):
        p = self.problem
        mut = PolynomialMutator(
            p.lb, p.ub, mutation_rate=0.5 / len(group), seed=int(self.generator.integers(2**32))
        )
        n = self.pop_size
        for _ in group:
            x = self.pop.get_solutions()
            a, b = tournaments(self.generator, convergence(self.pop.agents), 2 * n).reshape(2, n)
            y = self.crossover.batch(x[a], x[b]) if self.variation == "ga" else x + 0.5 * (x[a] - x[b])
            x[:, group] = mut.batch(y)[:, group]
            children = self.make_agents(x)
            rank = convergence(self.pop.agents + children)
            for i in np.flatnonzero(rank[n:] < rank[:n]):
                self.pop.agents[i] = children[i]

    def evolve(self, epoch):
        for _ in range(self.rounds):
            for group in self.groups:
                self.improve(group)
        if len(self.positions):
            for _ in range(self.problem.n_objs):
                n = self.pop_size
                x = self.pop.get_solutions()
                a, b = self.pairs(n)
                y = x[tournaments(self.generator, convergence(self.pop.agents), n)]
                y[:, self.positions] = self.mutator.batch(self.crossover.batch(x[a], x[b]))[:, self.positions]
                self.pop = distribute(self.pop.agents + self.make_agents(y), n, self.generator)
