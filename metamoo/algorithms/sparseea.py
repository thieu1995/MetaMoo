"""SparseEA with separately inherited latent values and activity masks."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.repairer import BoundRepair
from metamoo.core.space import BinaryVar, FloatVar
from metamoo.utils.pareto import front_indices, rank_agents


class SparseEA(RankedGA):
    def __init__(
        self, epoch, pop_size, *, probes=None, seed=None, repairer=None, verbose=False, save_history=False
    ):
        super().__init__(
            epoch, pop_size, seed=seed, repairer=repairer, verbose=verbose, save_history=save_history
        )
        if probes is not None and (not isinstance(probes, int) or probes < 1):
            raise ValueError("probes must be positive")
        self.probes = probes

    def ranking(self, f, epoch):
        return scores_from_fronts(f, front_indices(f))

    def sample(self, n):
        x = self.generator.uniform(self.problem.lb, self.problem.ub, (n, self.problem.n_dims))
        x[:, self.binary] = 1.0
        return x

    def probe(self):
        """Evaluate one sparse vector per feature, retaining only the active value until selection."""
        agents = []
        d = self.problem.n_dims
        for start in range(0, d, 128):
            ids = np.arange(start, min(start + 128, d))
            x = np.zeros((len(ids), d))
            x[np.arange(len(ids)), ids] = np.where(
                self.binary[ids], 1.0, self.generator.uniform(self.problem.lb[ids], self.problem.ub[ids])
            )
            batch = self.make_agents(x)
            for a, i in zip(batch, ids):
                self.single[a] = (i, a.solution[i])
                a.solution = None
            agents.extend(batch)
        for rank, front in enumerate(rank_agents(agents), 1):
            self.fitness[front] += rank
        return agents

    def setup_sparse(self):
        lb, ub = self.problem.lb, self.problem.ub
        if any(type(b) not in (FloatVar, BinaryVar) for b in self.problem.bounds) or np.any(
            (lb > 0) | (ub < 0)
        ):
            raise ValueError("Use binary or real variables with zero in their bounds")
        if self._default_repair:
            self.repairer = BoundRepair(lb, ub)
        self.binary = np.concatenate([np.full(b.n_vars, type(b) is BinaryVar) for b in self.problem.bounds])
        self.crossover = SBXCrossover(lb, ub, crossover_rate=1, eta=20)
        self.mutator = PolynomialMutator(lb, ub)
        self.crossover.generator = self.mutator.generator = self.generator

    def initialization(self):
        self.setup_sparse()
        lb = self.problem.lb
        self.fitness = np.zeros(len(lb))
        self.single = {}
        trials = []
        for _ in range(self.probes or (1 if self.binary.all() else 5)):
            trials.extend(self.probe())
        dec = self.sample(self.pop_size)
        mask = np.zeros_like(dec, bool)
        for row in mask:
            row[tournaments(self.generator, self.fitness, self.generator.integers(1, len(lb) + 1))] = True
        initial = self.make_agents(dec * mask)
        self.keep(initial + trials, dict(zip(initial, zip(dec, mask))), 0)
        self.single.clear()

    def post_initialization_hook(self):
        pass

    def keep(self, pool, genes, epoch):
        unique = {}
        for a in pool:
            key = tuple(a.costs)
            if key not in unique or unique[key].cv > a.cv:
                unique[key] = a
        self.select(list(unique.values()) if len(unique) >= self.pop_size else pool, epoch)
        for a in self.pop.agents:
            if a in self.single:
                i, value = self.single[a]
                row = self.sample(1)[0]
                row[i] = value
                mask = np.zeros(len(row), bool)
                mask[i] = True
                a.solution = row * mask
                genes[a] = (row, mask)
        self.values, self.mask = map(np.array, zip(*(genes[a] for a in self.pop.agents)))

    def flip(self, row, allowed):
        add = self.generator.random() < 0.5
        ids = np.flatnonzero(allowed & (row != add))
        if len(ids):
            score = self.fitness[ids] * (1 if add else -1)
            row[ids[tournaments(self.generator, score, 1)[0]]] = add

    def vary(self, a, b):
        child = self.mutator.batch(self.crossover.batch(a, b))
        child[:, self.binary] = 1
        return child, np.ones_like(child, bool)

    def evolve(self, epoch):
        a, b = self.mating()
        dec, allowed = self.vary(self.values[a], self.values[b])
        mask = self.mask[a].copy()
        for row, other, group in zip(mask, self.mask[b], allowed):
            self.flip(row, row != other)
            self.flip(row, group)
        children = self.make_agents(dec * mask)
        genes = dict(zip(self.pop.agents, zip(self.values, self.mask)))
        genes.update(zip(children, zip(dec, mask)))
        self.keep(self.pop.agents + children, genes, epoch)
