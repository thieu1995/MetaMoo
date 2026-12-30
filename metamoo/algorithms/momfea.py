"""Multiobjective multifactorial evolution (Gupta et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.cpsmoea import ordered
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Agent, Population


class MOMFEA(Optimizer):
    """Factorial selection and assortative mating across independently scored tasks."""

    def __init__(self, epoch, pop_size, *, tasks, rmp=1.0, **kwargs):
        super().__init__(**kwargs)
        self.tasks = tuple(tasks)
        if not self.tasks or pop_size < 2 * (1 + len(self.tasks)) or not 0 <= rmp <= 1:
            raise ValueError("Supply auxiliary tasks, at least two designs per task and rmp in [0,1]")
        self.epoch, self.pop_size, self.rmp = epoch, pop_size, rmp

    def evaluate_task(self, index, genes):
        task = self.problems[index]
        x = task.lb + genes[:, : task.n_dims] * (task.ub - task.lb)
        agents = task.evaluate_agents([task.repair_agent(Agent(row)) for row in x])
        for a, gene in zip(agents, genes):
            a.genome = gene.copy()
        self.nfe_counter += len(agents)
        return agents

    def initialization(self):
        self.problems = (self.problem, *self.tasks)
        d = max(p.n_dims for p in self.problems)
        rng = self.generator
        self.cross = SBXCrossover(np.zeros(d), np.ones(d), seed=int(rng.integers(2**32)))
        self.mutate = PolynomialMutator(np.zeros(d), np.ones(d), seed=int(rng.integers(2**32)))
        self.groups = []
        for i, ids in enumerate(np.array_split(np.arange(self.pop_size), len(self.problems))):
            if i:
                p = self.problems[i]
                seed = p.seed
                p.set_seed(int(rng.integers(2**32)))
                p.seed = seed
            self.groups.append(ordered(self.evaluate_task(i, rng.random((len(ids), d)))))
        self.pop = Population(self.groups[0])

    def probabilities(self):
        matrix = np.full((len(self.groups), len(self.groups)), float(self.rmp))
        np.fill_diagonal(matrix, 1)
        return matrix

    def fallback(self, parent, task):
        return parent

    def evolve(self, epoch):
        self.transfer = self.probabilities()
        n = self.pop_size
        skills = np.repeat(np.arange(len(self.groups)), list(map(len, self.groups)))
        rank = np.concatenate([np.arange(len(group)) for group in self.groups])
        genes = np.array([a.genome for group in self.groups for a in group])
        first = tournaments(self.generator, rank, n)
        second = np.roll(first, n // 2)
        left, right = skills[first], skills[second]
        other = genes[second]
        for i in np.flatnonzero(self.generator.random(n) >= self.transfer[left, right]):
            other[i] = self.fallback(genes[first[i]], left[i])
        children = self.mutate.batch(self.cross.batch(genes[first], other))
        for i, group in enumerate(self.groups):
            new = self.evaluate_task(i, children[left == i])
            self.groups[i] = ordered(group + new)[: len(group)]
        self.pop = Population(self.groups[0])
        self.task_fronts = [self.find_extreme_points(g) for g in self.groups]
