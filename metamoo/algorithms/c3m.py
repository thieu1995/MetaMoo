"""Process individual constraints in order of difficulty."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices


class C3M(CooperativeOptimizer):
    """Single-constraint subpopulations guide sequential restarts."""

    def __init__(self, epoch, pop_size, *, switch=0.7, variation="de", **kwargs):
        super().__init__(epoch, pop_size, variation=variation, **kwargs)
        if not 0 <= switch <= 1:
            raise ValueError("switch must be in [0,1]")
        self.switch = switch

    def post_initialization_hook(self):
        self.groups = [self.pop for _ in self.pop.get_constraints().T]
        self.phase = -1
        self.previous = np.abs(self.pop.get_costs()).sum()
        self.order = []
        self.elites = []
        self.scores = SPEA2.fitness(self.pop.get_costs())[0]

    def select(self, pool, phase):
        pop = Population(pool)
        cv = None
        if phase == len(self.groups):
            cv = pop.get_cv()
        elif phase >= 0:
            cv = np.maximum(pop.get_constraints()[:, phase], 0)
        return strength_selection(pool, self.pop_size, cv)

    def advance(self):
        f = np.vstack([p.get_costs() for p in self.groups])
        rank = np.empty(len(f), int)
        for r, row in enumerate(front_indices(f)):
            rank[row] = r
        ranks = rank.reshape(len(self.groups), -1)
        if self.phase < 0:
            self.order = list(ranks.min(1).argsort()[::-1])
        else:
            self.order = [i for i in self.order if ranks[i].max() > ranks[self.phase].min()]
        if self.order:
            self.phase = self.order.pop(0)
            fresh = self.problem.generate_population(self.pop_size)
            self.nfe_counter += self.pop_size
            self.pop, self.scores = self.select(fresh.agents, self.phase)
        else:
            self.join()

    def join(self):
        self.phase = len(self.groups)
        pool = self.elites + [a for p in self.groups for a in p.agents] + self.pop.agents
        self.pop, self.scores = self.select(pool, self.phase)

    def evolve(self, epoch):
        k = len(self.groups)
        if self.phase < k and (not k or epoch / self.epoch >= self.switch):
            self.join()
        new = self.breed(self.pop, self.scores, self.pop_size)
        self.pop, self.scores = self.select(self.pop.agents + new, self.phase)
        if self.phase < k:
            self.groups = [self.select(p.agents + new, j)[0] for j, p in enumerate(self.groups)]
            feasible = [a for a in new + self.pop.agents if a.cv == 0]
            self.elites = self.find_extreme_points(self.elites + feasible)
            if len(self.elites) > self.pop_size:
                self.elites = self.sort_pop_by_crowding_distance(self.elites)[: self.pop_size]
            f = self.pop.get_costs()
            total = np.abs(f).sum()
            stable = abs(total - self.previous) <= 0.001 * np.abs(f).mean() * 10.0 ** (f.shape[1] - 2)
            self.previous = total
            if stable and len(front_indices(f, 1)[0]) == len(f):
                self.advance()
