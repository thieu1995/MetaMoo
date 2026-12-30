#!/usr/bin/env python
# Created by "Thieu" at 10:56 AM, 10/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from copy import deepcopy
from typing import Dict, List, Tuple, Union

import numpy as np

from metamoo.core.prototype import Agent, Population
from metamoo.core.space import (
    BaseVar,
    BinaryVar,
    BoolVar,
    FloatVar,
    IntegerVar,
    MixedSetVar,
    PermutationVar,
    StringVar,
)


class Problem:
    objectives_batch = None
    constraints_batch = None
    SUPPORTED_VARS = (IntegerVar, FloatVar, PermutationVar, StringVar, BinaryVar, BoolVar, MixedSetVar)
    SUPPORTED_ARRAYS = (list, tuple, np.ndarray)

    def __init__(self, bounds: Union[List, Tuple, np.ndarray, BaseVar], *, directions=None, **kwargs):
        self._bounds, self.lb, self.ub = None, None, None
        self.seed = None
        self.name = "P"
        self.n_objs = None
        self.n_dims, self.save_history = None, False
        self._n_constraints = None
        self.tpf = None  # True pareto front
        self.__set_keyword_arguments(kwargs)
        self.directions = None
        self._signs = None
        if directions is not None:
            directions = tuple(directions)
            if any(d not in ("min", "max") for d in directions):
                raise ValueError("Use 'min' or 'max' for each objective")
            if self._n_objs is not None and self.n_objs != len(directions):
                raise ValueError("directions must match n_objs")
            self.n_objs = len(directions)
            self.directions = directions
            self._signs = np.array([1 if d == "min" else -1 for d in directions])
            self._signs.setflags(write=False)
        self.set_bounds(bounds)

    @property
    def n_objs(self):
        """Infer the width on first evaluation or explicit inspection."""
        if self._n_objs is None:
            self.evaluate_agent(Agent(self.generate_solution_with_bounds(deepcopy(self.bounds))))
        return self._n_objs

    @n_objs.setter
    def n_objs(self, value):
        if value is not None and (not isinstance(value, (int, np.integer)) or value < 2):
            raise ValueError("n_objs must be an integer >= 2")
        self._n_objs = value

    @property
    def bounds(self):
        return self._bounds

    def set_bounds(self, bounds):
        if isinstance(bounds, BaseVar):
            self._bounds = [
                bounds,
            ]
        elif type(bounds) in self.SUPPORTED_ARRAYS:
            self._bounds = []
            for bound in bounds:
                if not isinstance(bound, BaseVar):
                    raise ValueError(
                        f"Invalid bounds. All variables in bounds should be an instance of {self.SUPPORTED_VARS}"
                    )
                self._bounds.append(bound)
        else:
            raise TypeError(
                f"Invalid bounds. It should be type of {self.SUPPORTED_ARRAYS} or an instance of {self.SUPPORTED_VARS}"
            )
        if not self._bounds:
            raise ValueError("At least one variable is required")
        self.set_seed(self.seed)
        self.lb = np.concatenate([bound.lb for bound in self._bounds])
        self.ub = np.concatenate([bound.ub for bound in self._bounds])
        self.n_dims = len(self.lb)
        if not self.n_dims or np.any(self.lb > self.ub) or not np.isfinite([self.lb, self.ub]).all():
            raise ValueError("Bounds must be finite, nonempty and ordered")

    def set_seed(self, seed: int = None) -> None:
        self.seed = seed
        streams = np.random.SeedSequence(seed).spawn(len(self.bounds))
        for bound, stream in zip(self.bounds, streams):
            bound.seed = stream

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_name(self) -> str:
        """
        Returns:
            string: The name of the problem
        """
        return self.name

    def get_class_name(self) -> str:
        """Get class name."""
        return self.__class__.__name__

    def objectives(self, x: np.ndarray) -> Union[List, Tuple]:
        """Objective function

        Args:
            x (numpy.ndarray): Solution.

        Returns:
            Sequence of objective values.
        """
        raise NotImplementedError

    def constraints(self, x: np.ndarray, **kwargs) -> Union[List, Tuple]:
        """Return signed residuals g(x) <= 0. The default problem is unconstrained."""
        return None

    @property
    def constrained(self):
        return self.constraints_batch is not None or (
            self.constraints is not None
            and getattr(self.constraints, "__func__", None) is not Problem.constraints
        )

    def _evaluate_constraints(self, agents):
        if not self.constrained:
            return
        if self.constraints_batch is not None:
            g = np.asarray(self.constraints_batch(Population(agents).get_solutions()), dtype=float)
            if g.ndim == 1:
                g = g[:, None]
        else:
            g = np.asarray([np.atleast_1d(self.constraints(a.solution)) for a in agents], dtype=float)
        if g.ndim != 2 or len(g) != len(agents) or not g.shape[1] or not np.isfinite(g).all():
            raise ValueError("Expected a finite constraint matrix with one row per candidate")
        if self._n_constraints is not None and g.shape[1] != self._n_constraints:
            raise ValueError("Inconsistent number of constraints")
        self._n_constraints = g.shape[1]
        for agent, residuals in zip(agents, g.copy()):
            agent.violations = residuals
            agent.feasible = bool((residuals <= 0).all())

    @staticmethod
    def encode_solution_with_bounds(x, bounds):
        x_new = []
        for idx, var in enumerate(bounds):
            x_new.extend(np.atleast_1d(var.encode(x[idx])))
        return np.array(x_new)

    @staticmethod
    def decode_solution_with_bounds(x, bounds):
        x_new, n_vars = {}, 0
        for idx, var in enumerate(bounds):
            temp = var.decode(x[n_vars : n_vars + var.n_vars])
            if var.n_vars == 1:
                x_new[var.name] = temp[0]
            else:
                x_new[var.name] = temp
            n_vars += var.n_vars
        return x_new

    @staticmethod
    def correct_solution_with_bounds(x: Union[List, Tuple, np.ndarray], bounds: List) -> np.ndarray:
        x_new, n_vars = [], 0
        for idx, var in enumerate(bounds):
            x_new += list(var.correct(x[n_vars : n_vars + var.n_vars]))
            n_vars += var.n_vars
        return np.array(x_new)

    @staticmethod
    def generate_solution_with_bounds(
        bounds: Union[List, Tuple, np.ndarray], encoded: bool = True
    ) -> Union[List, np.ndarray]:
        x = [var.generate() for var in bounds]
        if encoded:
            return Problem.encode_solution_with_bounds(x, bounds)
        return x

    def encode_solution(self, x: Union[List, tuple, np.ndarray]) -> np.ndarray:
        """
        Encode the real-world solution to optimized solution (real-value solution)

        Args:
            x (Union[List, tuple, np.ndarray]): The real-world solution

        Returns:
            The real-value solution
        """
        return self.encode_solution_with_bounds(x, self.bounds)

    def decode_solution(self, x: np.ndarray) -> Dict:
        """
        Decode the encoded solution to real-world solution

        Args:
            x (np.ndarray): The real-value solution

        Returns:
            The real-world (decoded) solution
        """
        return self.decode_solution_with_bounds(x, self.bounds)

    def repair_agent(self, agent: Agent) -> Agent:
        agent.solution = self.correct_solution_with_bounds(agent.solution, self.bounds)
        return agent

    def generate_solution(self, encoded: bool = True) -> Union[List, np.ndarray]:
        """
        Generate the solution.

        Args:
            encoded (bool): Encode the solution or not

        Returns:
            the encoded/non-encoded solution for the problem
        """
        return self.generate_solution_with_bounds(self.bounds, encoded)

    def generate_empty_agent(self) -> Agent:
        # Generate random variables from space
        sol = self.generate_solution()
        return Agent(sol)

    def generate_agent(self) -> Agent:
        agent = self.generate_empty_agent()
        agent = self.evaluate_agent(agent)
        return agent

    def generate_population(self, n_agents: int = 100) -> Population:
        if self.objectives_batch is None and self.constraints_batch is None:
            return Population([self.generate_agent() for _ in range(n_agents)])
        agents = [self.generate_empty_agent() for _ in range(n_agents)]
        return Population(self.evaluate_agents(agents))

    def evaluate_agents(self, agents: List[Agent]) -> List[Agent]:
        """Evaluate a generation using an optional (n, d) -> (n, m) callable."""
        if not agents:
            return []
        if self.objectives_batch is None:
            if self.constraints_batch is None:
                return [self.evaluate_agent(agent) for agent in agents]
            matrix = np.asarray([self.objectives(a.solution) for a in agents], dtype=float)
        else:
            matrix = np.asarray(self.objectives_batch(Population(agents).get_solutions()), dtype=float)
        if (
            matrix.ndim != 2
            or len(matrix) != len(agents)
            or matrix.shape[1] < 2
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("objectives_batch must return a finite (n_agents, n_objs >= 2) matrix")
        if self._n_objs is None:
            self.n_objs = matrix.shape[1]
        elif matrix.shape[1] != self.n_objs:
            raise ValueError("Inconsistent number of objectives")
        for agent, values in zip(agents, matrix.copy()):
            agent.objectives = values
            agent.objective_signs = self._signs
        self._evaluate_constraints(agents)
        return agents

    def evaluate_agent(self, agent: Agent) -> Agent:
        if self.objectives_batch is not None or self.constraints_batch is not None:
            return self.evaluate_agents([agent])[0]
        values = np.asarray(self.objectives(agent.solution), dtype=float)
        if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
            raise ValueError("objectives must return a finite vector of at least two values")
        if self._n_objs is None:
            self.n_objs = values.size
        elif values.size != self.n_objs:
            raise ValueError("Inconsistent number of objectives")
        agent.objectives = values
        agent.objective_signs = self._signs
        self._evaluate_constraints([agent])
        return agent

    def get_true_pareto_front(self):
        return self.tpf
