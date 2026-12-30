"""Multiple trajectory search (Tseng and Chen)."""

import numpy as np

from metamoo.algorithms.nsls import farthest
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominates


class MTS(Optimizer):
    """Learn the best local search independently for each active trajectory."""

    def __init__(self, epoch, pop_size, *, probes=5, steps=45, foreground=5, tolerance=0.01, **kwargs):
        super().__init__(**kwargs)
        if not all(isinstance(x, int) and x > 0 for x in [probes, steps, foreground]) or not tolerance > 0:
            raise ValueError("Search counts and tolerance must be positive")
        self.epoch, self.pop_size = epoch, pop_size
        self.probes, self.steps, self.foreground, self.tolerance = probes, steps, foreground, tolerance

    def initialization(self):
        n = self.pop_size
        from metamoo.core.repairer import BoundRepair

        if self._default_repair:
            self.repairer = BoundRepair(self.problem.lb, self.problem.ub)
        self.width = self.problem.ub - self.problem.lb
        x = (1 + self.generator.random((n, len(self.width))).argsort(axis=0)) / n
        self.pop = Population(self.make_agents(self.problem.lb + x * self.width))
        self.archive = self.find_extreme_points(self.pop.agents)
        self.active = np.arange(n)
        self.improved = np.ones(n, bool)
        self.radius = np.tile(self.width * 0.5, (n, 1))

    def prune(self, n):
        if len(self.archive) > n:
            keep = farthest(Population(self.archive).get_costs(), n, self.generator)
            self.archive = [self.archive[i] for i in keep]

    def grade(self, trial, old):
        accepted = not any(
            dominates(a, trial) or (a.cv == trial.cv and np.array_equal(a.costs, trial.costs))
            for a in self.archive
        )
        if accepted:
            self.archive = [a for a in self.archive if not dominates(trial, a)] + [trial]
            if len(self.archive) > 10 * self.pop_size:
                self.prune(5 * self.pop_size)
        gain = trial.cv < old.cv or (trial.cv == old.cv and np.sign(old.costs - trial.costs).sum() > 0)
        return 9 * int(accepted) + 2 * int(gain), gain

    def local(self, i, mode):
        current = self.pop.agents[i]
        rng = self.generator
        if mode != 2 and not self.improved[i]:
            self.radius[i] *= 0.5
            if self.radius[i].max() < 1e-8:
                self.radius[i] = self.width * rng.uniform(0.4, 0.5, len(self.width))
        self.improved[i] = False
        score = 0
        for j in rng.permutation(len(self.width)):
            if mode == 2:
                lo, hi = self.problem.lb[j], self.problem.ub[j]
                while (hi - lo) / 10 >= self.tolerance:
                    step = (hi - lo) / 10
                    x = np.tile(current.solution, (11, 1))
                    x[:, j] = np.linspace(lo, hi, 11)
                    for trial in self.make_agents(x):
                        points, gain = self.grade(trial, current)
                        score += points
                        self.improved[i] |= gain
                        if dominates(trial, current):
                            current = trial
                    c = current.solution[j]
                    lo, hi = max(lo, c - 2 * step), min(hi, c + 2 * step)
            else:
                mask = np.arange(len(self.width)) == j if mode == 0 else rng.random(len(self.width)) < 0.25
                if not mask.any():
                    mask[j] = True
                for scale in (1, -0.5):
                    x = current.solution.copy()
                    x[mask] += scale * self.radius[i, mask] * rng.uniform(-1, 1, mask.sum())
                    trial = self.make_agent(x)
                    points, gain = self.grade(trial, current)
                    score += points
                    self.improved[i] |= gain
                    if not dominates(current, trial) and not np.array_equal(trial.costs, current.costs):
                        current = trial
                        break
        self.pop.agents[i] = current
        return score

    def evolve(self, epoch):
        grades = np.zeros(self.pop_size)
        for i in self.active:
            scores = np.zeros(3)
            for _ in range(self.probes):
                for j in range(3):
                    scores[j] += self.local(i, j)
            grades[i] = sum(self.local(i, scores.argmax()) for _ in range(self.steps))
        self.active = np.argsort(-grades, kind="stable")[: self.foreground]
        if epoch == self.epoch:
            self.prune(self.pop_size)
