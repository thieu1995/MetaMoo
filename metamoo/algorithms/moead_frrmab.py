"""Fitness-rate-rank multi-armed bandit for MOEA/D."""

from collections import deque

import numpy as np

from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Agent


def four_de(index, target, donors, scale=0.5, k=0.5):
    a, b, c, d, e = donors
    if index < 2:
        return target + scale * (a - b + (c - d if index == 1 else 0))
    return target + k * (target - a) + scale * (b - c + (d - e if index == 2 else 0))


def rank_credit(rewards, decay):
    order = np.argsort(-rewards, kind="stable")
    score = rewards * decay ** order.argsort()
    if score.sum() > 0:
        return score / score.sum()
    return np.zeros_like(score)


class OperatorMOEAD(MOEADDRA):
    """Differential operators shared by adaptive selection policies."""

    def __init__(self, epoch, pop_size, *, k=0.5, n_neighbors=None, max_replacements=2, **kwargs):
        if not 0 <= k <= 1:
            raise ValueError("k must be in [0, 1]")
        self.k = k
        if n_neighbors is None:
            n_neighbors = min(20, pop_size)
        if n_neighbors < 6:
            raise ValueError("Five donors and a separate target are required")
        super().__init__(
            epoch, pop_size, n_neighbors=n_neighbors, max_replacements=max_replacements, **kwargs
        )

    def post_initialization_hook(self):
        super().post_initialization_hook()
        if not self.custom_mutation:
            self.mutator = PolynomialMutator(
                self.problem.lb, self.problem.ub, self.mutation_rate, self.eta, seed=self.generator
            )

    def trial(self, i, indices, op):
        x = self.pop.agents[i].solution
        donors = [self.pop.agents[j].solution for j in indices[indices != i][:5]]
        mutant = four_de(op, x, donors, self.scale, self.k)
        if op < 2:
            mask = self.generator.random(len(x)) < self.cr
            mask[self.generator.integers(len(x))] = True
            mutant = np.where(mask, mutant, x)
        return self.make_agent(self.mutator.do(Agent(mutant)).solution)


class MOEADFRRMAB(OperatorMOEAD):
    """Use a sliding bandit window to learn the most rewarding DE strategy."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        window=None,
        exploration=5.0,
        decay=1.0,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, **kwargs)
        self.window = (pop_size + 1) // 2 if window is None else window
        if (
            not isinstance(self.window, int)
            or self.window < 1
            or not (0 < decay <= 1 and 0 <= exploration < np.inf)
        ):
            raise ValueError("Invalid bandit parameters")
        self.exploration, self.decay = exploration, decay

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.outcomes = deque(maxlen=self.window)
        self.uses = np.zeros(4, int)

    def select_operator(self):
        counts = np.zeros(4, int)
        rewards = np.zeros(4)
        for op, gain in self.outcomes:
            counts[op] += 1
            rewards[op] += gain
        missing = np.flatnonzero(counts == 0)
        if len(missing):
            return self.generator.choice(missing)
        bonus = self.exploration * np.sqrt(2 * np.log(counts.sum()) / counts)
        return (rank_credit(rewards, self.decay) + bonus).argmax()

    def evolve(self, epoch):
        children = []
        for i in self.subproblems(epoch):
            op = self.select_operator()
            self.uses[op] += 1
            indices = self.mating_pool(i)
            child = self.trial(i, indices, op)
            self.ideal = np.minimum(self.ideal, child.costs)
            old = self.costs[indices].copy()
            replaced = self.offer(child, indices)
            prior = self.scalarize(old, indices)
            current = self.scalarize(self.costs[indices], indices)
            improvement = (prior - current) / np.maximum(prior, 1e-12)
            self.outcomes.append((op, improvement.sum() if len(replaced) else 0.0))
            children.append(child)
        self.update_archive(children)
