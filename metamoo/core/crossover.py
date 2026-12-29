#!/usr/bin/env python
# Created by "Thieu" at 10:01 AM, 16/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from metamoo.core.prototype import Agent


class Crossover(ABC):
    def __init__(self, crossover_rate=0.8, seed=None, **kwargs):
        self.crossover_rate = crossover_rate
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    @abstractmethod
    def do(self, agents: List[Agent]) -> Agent:
        pass


class ArithmeticCrossover(Crossover):
    def __init__(self, crossover_rate=0.8, seed=None, **kwargs):
        super().__init__(crossover_rate, seed, **kwargs)

    def do(self, parents: List[Agent]) -> Agent:
        if self.generator.random() >= self.crossover_rate:
            return parents[self.generator.integers(2)].copy()

        rr = self.generator.uniform()
        vec1 = np.multiply(rr, parents[0].solution) + np.multiply((1 - rr), parents[1].solution)
        vec2 = np.multiply(rr, parents[1].solution) + np.multiply((1 - rr), parents[0].solution)
        agent1 = Agent(solution=vec1)
        agent2 = Agent(solution=vec2)
        return agent1 if self.generator.random() < 0.5 else agent2


class UniformCrossover(Crossover):
    def __init__(self, crossover_rate=0.8, seed=None, **kwargs):
        super().__init__(crossover_rate, seed, **kwargs)

    def do(self, parents: List[Agent]) -> Agent:
        if self.generator.random() >= self.crossover_rate:
            return parents[self.generator.integers(2)].copy()

        mask = self.generator.integers(0, 2, size=len(parents[0].solution), dtype=bool)
        vec1 = np.where(mask, parents[0].solution, parents[1].solution)
        vec2 = np.where(mask, parents[1].solution, parents[0].solution)
        agent1 = Agent(solution=vec1)
        agent2 = Agent(solution=vec2)
        return agent1 if self.generator.random() < 0.5 else agent2


class OnePointCrossover(Crossover):
    def __init__(self, crossover_rate=0.8, seed=None, **kwargs):
        super().__init__(crossover_rate, seed, **kwargs)

    def do(self, parents: List[Agent]) -> Agent:
        if self.generator.random() >= self.crossover_rate:
            return parents[self.generator.integers(2)].copy()

        point = self.generator.choice(range(0, len(parents[0].solution)))
        vec1 = np.concatenate([parents[0].solution[:point], parents[1].solution[point:]])
        vec2 = np.concatenate([parents[1].solution[:point], parents[0].solution[point:]])
        agent1 = Agent(solution=vec1)
        agent2 = Agent(solution=vec2)
        return agent1 if self.generator.random() < 0.5 else agent2


class MultiPointsCrossover(Crossover):
    def __init__(self, crossover_rate=0.8, seed=None, **kwargs):
        super().__init__(crossover_rate, seed, **kwargs)

    def do(self, parents: List[Agent]) -> Agent:
        if self.generator.random() >= self.crossover_rate:
            return parents[self.generator.integers(2)].copy()

        idxs = self.generator.choice(len(parents[0].solution) + 1, 2, replace=False)
        cut1, cut2 = np.min(idxs), np.max(idxs)
        vec1 = np.concatenate(
            [parents[0].solution[:cut1], parents[1].solution[cut1:cut2], parents[0].solution[cut2:]]
        )
        vec2 = np.concatenate(
            [parents[1].solution[:cut1], parents[0].solution[cut1:cut2], parents[1].solution[cut2:]]
        )
        agent1 = Agent(solution=vec1)
        agent2 = Agent(solution=vec2)
        return agent1 if self.generator.random() < 0.5 else agent2


class SBXCrossover(Crossover):
    """Bounded simulated binary crossover. Return one randomly oriented child per pair."""

    def __init__(self, lb, ub, crossover_rate=0.9, eta=15, seed=None):
        super().__init__(crossover_rate, seed)
        if not 0 <= crossover_rate <= 1 or not np.isfinite(eta) or eta <= 0:
            raise ValueError("SBX requires a probability in [0, 1] and positive eta")
        self.lb, self.ub = np.broadcast_arrays(np.asarray(lb, float), np.asarray(ub, float))
        if not np.isfinite([self.lb, self.ub]).all() or (self.lb > self.ub).any():
            raise ValueError("Expected finite ordered bounds")
        self.eta = eta

    def batch(self, first, second):
        x, y = np.broadcast_arrays(np.asarray(first, float), np.asarray(second, float))
        x, y = np.clip(x, self.lb, self.ub), np.clip(y, self.lb, self.ub)
        rng = self.generator
        active = (rng.random((len(x), 1)) < self.crossover_rate) & (rng.random(x.shape) < 0.5)
        rows, cols = np.nonzero(active & (np.abs(x - y) > 1e-14))
        left = np.minimum(x[rows, cols], y[rows, cols])
        right = np.maximum(x[rows, cols], y[rows, cols])
        span = right - left
        low, high = (
            np.broadcast_to(self.lb, x.shape)[rows, cols],
            np.broadcast_to(self.ub, x.shape)[rows, cols],
        )
        upper = rng.random(len(rows)) < 0.5
        # Deb's bounded SBX inverse CDF, evaluated on the chosen side.
        beta = 1 + 2 * np.where(upper, high - right, left - low) / span
        alpha = 2 - beta ** (-(self.eta + 1))
        u = rng.random(len(rows)) * alpha
        spread = np.where(u <= 1, u, 1 / (2 - u)) ** (1 / (self.eta + 1))
        result = x.copy()
        result[rows, cols] = (left + right + np.where(upper, span, -span) * spread) / 2
        return np.clip(result, self.lb, self.ub)

    def do(self, parents):
        return Agent(self.batch([parents[0].solution], [parents[1].solution])[0])
