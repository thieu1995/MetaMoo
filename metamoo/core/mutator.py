#!/usr/bin/env python
# Created by "Thieu" at 11:01 AM, 16/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from abc import ABC, abstractmethod

import numpy as np

from metamoo.core.prototype import Agent


class Mutator(ABC):
    def __init__(self, kind="single", mutation_rate=0.05, seed=None, **kwargs):
        self.kind = kind
        self.mutation_rate = mutation_rate
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    @abstractmethod
    def do(self, agent: Agent) -> Agent:
        pass


class SwapMutator(Mutator):
    def __init__(self, kind="single", mutation_rate=0.1, seed=None, **kwargs):
        super().__init__(kind, mutation_rate, seed, **kwargs)

    def do(self, agent: Agent) -> Agent:
        if len(agent.solution) < 2:
            return agent
        if self.kind == "single":
            if self.generator.random() < self.mutation_rate:
                j1, j2 = self.generator.choice(range(0, len(agent.solution)), 2, replace=False)
                agent.solution[j1], agent.solution[j2] = agent.solution[j2], agent.solution[j1]
            return agent
        else:  # multi-point
            for idx in range(len(agent.solution)):
                if self.generator.random() < self.mutation_rate:
                    idx_swap = self.generator.choice(list(set(range(0, len(agent.solution))) - {idx}))
                    agent.solution[idx], agent.solution[idx_swap] = (
                        agent.solution[idx_swap],
                        agent.solution[idx],
                    )
            return agent


class UniformFlipMutator(Mutator):
    def __init__(self, kind="single", mutation_rate=0.1, seed=None, lb=None, ub=None, **kwargs):
        super().__init__(kind, mutation_rate, seed, **kwargs)
        self.lb = lb
        self.ub = ub

    def do(self, agent: Agent) -> Agent:
        if self.kind == "single":
            if self.generator.random() < self.mutation_rate:
                idx = self.generator.integers(0, len(agent.solution))
                agent.solution[idx] = self.generator.uniform(self.lb[idx], self.ub[idx])
            return agent
        else:  # multi-point
            mutation_child = self.generator.uniform(self.lb, self.ub)
            flag_child = self.generator.uniform(0, 1, len(agent.solution)) < self.mutation_rate
            vec = np.where(flag_child, mutation_child, agent.solution)
            agent.solution = vec
            return agent


class GaussianFlipMutator(Mutator):
    def __init__(self, kind="single", mutation_rate=0.1, seed=None, loc=None, scale=None, **kwargs):
        super().__init__(kind, mutation_rate, seed, **kwargs)
        self.loc = 0 if loc is None else loc
        self.scale = 1 if scale is None else scale

    def do(self, agent: Agent) -> Agent:
        loc = np.broadcast_to(self.loc, agent.solution.shape)
        scale = np.broadcast_to(self.scale, agent.solution.shape)
        if self.kind == "single":
            if self.generator.random() < self.mutation_rate:
                idx = self.generator.integers(0, len(agent.solution))
                agent.solution[idx] = self.generator.normal(loc[idx], scale[idx])
            return agent
        else:  # multi-point
            mutation_child = self.generator.normal(loc, scale)
            flag_child = self.generator.uniform(0, 1, len(agent.solution)) < self.mutation_rate
            vec = np.where(flag_child, mutation_child, agent.solution)
            agent.solution = vec
            return agent


class InversionMutator(Mutator):
    def __init__(self, kind="single", mutation_rate=0.1, seed=None, **kwargs):
        super().__init__(kind, mutation_rate, seed, **kwargs)

    def do(self, agent: Agent) -> Agent:
        if self.generator.random() < self.mutation_rate:
            cut1, cut2 = sorted(self.generator.choice(len(agent.solution) + 1, 2, replace=False))
            temp = agent.solution[cut1:cut2]
            agent.solution[cut1:cut2] = temp[::-1]
        return agent


class ScrambleMutator(Mutator):
    def __init__(self, kind="single", mutation_rate=0.1, seed=None, **kwargs):
        super().__init__(kind, mutation_rate, seed, **kwargs)

    def do(self, agent: Agent) -> Agent:
        if self.generator.random() < self.mutation_rate:
            cut1, cut2 = sorted(self.generator.choice(len(agent.solution) + 1, 2, replace=False))
            temp = agent.solution[cut1:cut2]
            self.generator.shuffle(temp)
            agent.solution[cut1:cut2] = temp
        return agent


class PolynomialMutator(Mutator):
    """Bounded polynomial mutation with independent per-variable probability (default 1/d)."""

    def __init__(self, lb, ub, mutation_rate=None, eta=20, seed=None):
        super().__init__("multi", mutation_rate, seed)
        if (mutation_rate is not None and not 0 <= mutation_rate <= 1) or not np.isfinite(eta) or eta <= 0:
            raise ValueError("Mutation requires a probability in [0, 1] and positive eta")
        self.lb, self.ub = np.broadcast_arrays(np.asarray(lb, float), np.asarray(ub, float))
        if not np.isfinite([self.lb, self.ub]).all() or (self.lb > self.ub).any():
            raise ValueError("Expected finite ordered bounds")
        self.eta = eta

    def batch(self, solutions):
        x = np.clip(np.asarray(solutions, float), self.lb, self.ub)
        probability = 1 / x.shape[1] if self.mutation_rate is None else self.mutation_rate
        span = self.ub - self.lb
        active = (self.generator.random(x.shape) < probability) & (span > 0)
        width = np.broadcast_to(span, x.shape)[active]
        position = (x[active] - np.broadcast_to(self.lb, x.shape)[active]) / width
        u = self.generator.random(len(position))
        tail = 2 * np.minimum(u, 1 - u)
        remaining = np.where(u < 0.5, 1 - position, position)
        delta = 1 - (tail + (1 - tail) * remaining ** (self.eta + 1)) ** (1 / (self.eta + 1))
        x[active] += width * np.where(u < 0.5, -delta, delta)
        return np.clip(x, self.lb, self.ub)

    def do(self, agent):
        agent.solution = self.batch([agent.solution])[0]
        return agent
