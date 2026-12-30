"""Memetic Pareto archived evolution strategy."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.grid import cells


class MPAES(GeneticOptimizer):
    def __init__(self, *args, moves=10, failures=5, trials=20, divisions=10, **kwargs):
        super().__init__(*args, **kwargs)
        if any(not isinstance(i, int) or i < 1 for i in (moves, failures, trials, divisions)):
            raise ValueError("Expected positive integer budgets and grid resolution")
        self.moves, self.failures, self.trials, self.divisions = moves, failures, trials, divisions

    def post_initialization_hook(self):
        self.update_archive(self.pop.agents)

    def density(self, agents):
        counts = np.empty(len(agents), int)
        for ids in cells(Population(agents).get_costs(), self.divisions):
            counts[ids] = len(ids)
        return counts

    def offer(self, archive, child, parents):
        if any(
            self.dominates(a, child) or (a.cv == child.cv and np.array_equal(a.costs, child.costs))
            for a in archive
        ):
            return False, False
        counts = self.density(archive + [child] + parents)
        n = len(archive)
        sparse = counts[n] < counts[n + 1 :].max()
        survivors = [a for a in archive if not self.dominates(child, a)]
        improved = len(survivors) < n
        if len(survivors) < self.pop_size:
            archive[:] = survivors + [child]
        elif counts[n] < counts[:n].max():
            dense = np.flatnonzero(counts[:n] == counts[:n].max())
            archive[self.generator.choice(dense)] = child
        return improved, sparse

    def search(self, current):
        local = [a for a in self.archive if not self.dominates(a, current) and a is not current] + [current]
        fails = 0
        for _ in range(self.moves):
            trial = self.make_agent(self.mutator.do(current.copy()).solution)
            if self.dominates(current, trial):
                fails += 1
                if fails >= self.failures:
                    break
                continue
            _, sparse = self.offer(local, trial, [current])
            self.offer(self.archive, trial, [current])
            if self.dominates(trial, current):
                current, fails = trial, 0
            elif sparse:
                current = trial
        return current

    def recombine(self, parents):
        for _ in range(self.trials):
            pool = parents + self.archive
            pair = [pool[i] for i in self.generator.choice(len(pool), 2, replace=False)]
            child = self.make_agent(self.crossover.do(pair).solution)
            if any(self.offer(self.archive, child, pair)):
                return child
        return self.archive[tournaments(self.generator, self.density(self.archive), 1)[0]]

    def evolve(self, epoch):
        parents = [self.search(a) for a in self.pop.agents]
        self.pop = Population([self.recombine(parents) for _ in parents])
