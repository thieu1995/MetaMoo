#!/usr/bin/env python
# Created by "Thieu" at 2:41 PM, 16/10/2024 --------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from abc import ABC, abstractmethod

import numpy as np

from metamoo.core.prototype import Agent


class Repairer(ABC):
    @abstractmethod
    def do(self, agent: Agent) -> Agent:
        pass


class BoundRepair(Repairer):
    def __init__(self, lb=None, ub=None):
        self.lb = np.asarray(lb)
        self.ub = np.asarray(ub)

    def do(self, agent: Agent) -> Agent:
        sol = np.clip(agent.solution, self.lb, self.ub)
        agent.solution = sol
        return agent


class UniformRandomRepair(Repairer):
    def __init__(self, lb=None, ub=None, seed=None):
        self.lb = np.asarray(lb)
        self.ub = np.asarray(ub)
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agent: Agent) -> Agent:
        sol = agent.solution
        mask = (sol < self.lb) | (sol > self.ub)
        sol[mask] = self.generator.uniform(
            np.broadcast_to(self.lb, sol.shape)[mask], np.broadcast_to(self.ub, sol.shape)[mask]
        )
        agent.solution = sol
        return agent


class GaussianRandomRepair(Repairer):
    def __init__(self, loc=None, scale=None, lb=None, ub=None, seed=None):
        self.loc = loc
        self.scale = scale
        if loc is None:
            self.loc = np.zeros(len(lb))
        if scale is None:
            self.scale = np.ones(len(lb))
        self.lb = np.asarray(lb)
        self.ub = np.asarray(ub)
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agent: Agent) -> Agent:
        sol = agent.solution
        mask = (sol < self.lb) | (sol > self.ub)
        sol[mask] = self.generator.normal(
            np.broadcast_to(self.loc, sol.shape)[mask], np.broadcast_to(self.scale, sol.shape)[mask]
        )
        sol = np.clip(sol, self.lb, self.ub)
        agent.solution = sol
        return agent


class CircularRepair(Repairer):
    def __init__(self, lb=None, ub=None):
        self.lb = np.asarray(lb)
        self.ub = np.asarray(ub)

    def do(self, agent: Agent) -> Agent:
        range_size = self.ub - self.lb
        wrapped = self.lb + (agent.solution - self.lb) % np.where(range_size, range_size, 1)
        outside = (agent.solution < self.lb) | (agent.solution > self.ub)
        agent.solution = np.where(range_size == 0, self.lb, np.where(outside, wrapped, agent.solution))
        return agent
