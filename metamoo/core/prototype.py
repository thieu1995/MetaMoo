#!/usr/bin/env python
# Created by "Thieu" at 11:24 AM, 10/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from typing import List

import numpy as np


class Agent:
    def __init__(self, solution=None, objectives=None, violations=None, feasible=None, objective_signs=None):
        self.objective_signs = objective_signs
        self.solution = solution  # The solution (variables) representing the Agent
        self.objectives = objectives  # Objective values after evaluation
        self.violations = violations  # Amount of violation for each constraint
        self.feasible = feasible  # Feasibility status (True/False)

    @property
    def cv(self):
        """Sum of positive constraint residuals. A feasible agent has zero violation."""
        return 0.0 if self.violations is None else float(np.maximum(self.violations, 0).sum())

    @property
    def costs(self):
        """Minimization coordinates for selection. Public objectives retain their natural units."""
        if self.objective_signs is None:
            return self.objectives
        return self.objectives * self.objective_signs

    def __repr__(self):
        return (
            f"Agent(vars={self.solution}, objs={self.objectives}, "
            f"violations={self.violations}, feasible={self.feasible})"
        )

    def to_str(self):
        return f"Agent(objs={self.objectives})"

    def copy(self):
        """Custom copy method to create a shallow copy of the Agent."""
        return Agent(
            solution=None if self.solution is None else self.solution.copy(),
            objectives=None if self.objectives is None else self.objectives.copy(),
            violations=None if self.violations is None else self.violations.copy(),
            feasible=self.feasible,
            objective_signs=self.objective_signs,
        )


class Population:
    def __init__(self, agents: List[Agent]):
        self.agents = agents

    def get_agents(self) -> List[Agent]:
        return self.agents

    def set_agents(self, agents: List[Agent]):
        self.agents = agents

    def empty_population(self):
        self.agents = []

    def copy(self):
        """Custom copy method to create a new Population object."""
        # Create a new list of agents by calling copy() on each Agent
        new_agents = [agent.copy() for agent in self.agents]
        return Population(new_agents)

    def get_constraints(self):
        """Signed residuals, with zero columns for an unconstrained population."""
        return np.array([a.violations if a.violations is not None else [] for a in self.agents], dtype=float)

    def get_cv(self):
        return np.array([a.cv for a in self.agents], dtype=float)

    def get_solutions(self):
        return np.array([agent.solution for agent in self.agents])

    def get_costs(self):
        return np.array([a.costs for a in self.agents])

    def get_objectives(self):
        return np.array([agent.objectives for agent in self.agents])
