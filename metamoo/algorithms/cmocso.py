"""Competitive and cooperative constrained swarm optimizer."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Agent, Population


class CMOCSO(CooperativeOptimizer):
    def post_initialization_hook(self):
        self.limit = self.epsilon = self.pop.get_cv().max()
        self.coop, self.scores = strength_selection(self.pop.agents, self.pop_size)
        self.velocities = np.zeros_like(self.pop.get_solutions(), dtype=float)
        self.update_feasible(self.pop.agents)

    def update_feasible(self, agents):
        feasible = [a for a in agents if a.cv == 0]
        if feasible:
            front = self.find_extreme_points((self.archive or []) + feasible)
            self.archive = strength_selection(front, self.pop_size)[0].agents

    def relax(self, cv, t):
        self.limit = max(self.limit, cv.max())
        if t >= 0.9:
            self.epsilon = 0.0
        elif np.mean(cv <= 1e-6) < 0.95:
            self.epsilon *= 0.95
        else:
            self.epsilon = self.limit * (1 - t / 0.9) ** 2

    def compete(self, t):
        x, v = self.pop.get_solutions(), self.velocities
        cv = self.pop.get_cv()
        score, _ = SPEA2.fitness(self.pop.get_costs(), np.where(cv < self.epsilon, 0, cv))
        a, b = self.generator.permutation(len(x))[: 2 * (len(x) // 2)].reshape(2, -1)
        better = score[a] <= score[b]
        i, j = np.where(better, b, a), np.where(better, a, b)
        r, s = self.generator.random((2, len(i), 1))
        gain = 10 if t == 0 else 1 + (self.problem.n_objs * (1 - t)) ** 2
        w = r * v[i] + s * gain * (x[j] - x[i])
        y = x[i] + w + self.generator.choice([-1, 1]) * r * (w - v[i])
        trials = np.clip(np.vstack((y, x[j])), self.problem.lb, self.problem.ub)
        mutated = [self.mutator.do(Agent(z)).solution for z in trials]
        return self.make_agents(mutated), np.vstack((w, v[j]))

    def evolve(self, epoch):
        self.relax(self.pop.get_cv(), epoch / self.epoch)
        children, w = self.compete((epoch - 1) / self.epoch)
        motion = dict(zip(self.pop.agents + children, np.vstack((self.velocities, w))))
        children += self.breed(self.coop, self.scores, self.pop_size)
        self.update_feasible(children)
        self.coop, self.scores = strength_selection(self.coop.agents + children, self.pop_size)
        pool = self.pop.agents + children
        cv = Population(pool).get_cv()
        self.pop, _ = strength_selection(pool, self.pop_size, np.where(cv < self.epsilon, 0, cv))
        zero = np.zeros(self.problem.n_dims)
        self.velocities = np.array([motion.get(a, zero) for a in self.pop.agents])
