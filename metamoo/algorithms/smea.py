"""Self-organizing multiobjective evolution (Zhang et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.smsemoa import SMSEMOA
from metamoo.core.prototype import Agent
from metamoo.utils.pareto import rank_agents
from metamoo.utils.som import DecisionMap


class SMEA(SMSEMOA):
    """Steady-state DE over neighbours of a learned decision map."""

    min_population = 3

    def __init__(self, epoch, pop_size, *, neighbors=5, rate=0.7, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if neighbors < 2:
            raise ValueError("DE needs two neighbours")
        self.neighbors, self.rate = neighbors, rate

    def post_initialization_hook(self):
        self.map = DecisionMap(self.pop.get_solutions(), self.problem.n_objs - 1, self.neighbors, self.rate)

    def evolve(self, epoch):
        rng = self.generator
        order = self.map.assign(self.pop.get_solutions(), rng, epoch, self.epoch)
        pool = self.pop.agents
        for i, row in enumerate(self.map.near):
            a, b = rng.choice(order[row] if rng.random() < 0.9 else self.pop_size, 2, replace=False)
            y = pool[order[i]].solution + 0.5 * (pool[a].solution - pool[b].solution)
            pool.append(self.make_agent(self.mutator.do(Agent(y)).solution))
            fronts = rank_agents(pool)
            f = self.pop.get_costs()
            if len(fronts) == 1:
                worst = self.victim(f)
            else:
                d = cdist(f, f)
                np.fill_diagonal(d, np.inf)
                last = fronts[-1]
                worst = last[d[last].min(1).argmin()]
            pool.pop(worst)
        self.map.observe(self.pop.get_solutions())
