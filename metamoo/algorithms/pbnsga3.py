"""Pareto bi-indicator surrogate-assisted NSGA-III."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.pbrvea import indicator_front
from metamoo.core.prototype import Agent, Population
from metamoo.core.selector import Nsga3Selector
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design


class PBNSGA3(SurrogateOptimizer):
    def __init__(self, epoch, pop_size, *, inner=15, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, inner=inner, **kwargs)
        self.ref_dirs = ref_dirs
        self.selector = Nsga3Selector()

    def select(self, pool, ideal):
        fronts = rank_agents(pool, limit=self.pop_size)
        return Population(self.selector.do(pool, fronts, self.pop_size, self.directions, ideal))

    def post_initialization_hook(self):
        self.directions = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.pop = self.select(self.pop.agents, self.pop.get_costs().min(axis=0))

    def evolve(self, epoch):
        data = Population(self.evaluated)
        known = data.get_solutions()
        model = Kriging().fit(known, data.get_costs())
        trial = self.pop
        ideal = trial.get_costs().min(axis=0)
        for _ in range(self.inner):
            x = self.vary(trial.get_solutions(), self.pop_size)
            f = model.predict(x)
            ideal = np.minimum(ideal, f.min(axis=0))
            predicted = [Agent(solution=row, objectives=cost) for row, cost in zip(x, f)]
            trial = self.select(trial.agents + predicted, ideal)
        ids = unseen(trial.get_solutions(), known)
        if len(ids):
            chosen = indicator_front(trial.get_costs()[ids], self.pop.get_costs())
            points = trial.get_solutions()[ids[chosen]]
        else:
            points = self.sample(1)
        pool = self.pop.agents + self.evaluate_infill(points)
        self.pop = self.select(pool, Population(pool).get_costs().min(axis=0))
