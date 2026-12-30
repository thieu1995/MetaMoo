#!/usr/bin/env python
# Created by "Thieu" at 9:08 AM, 16/10/2024 --------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import time
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from metamoo.core.problem import Problem
from metamoo.core.prototype import Agent
from metamoo.core.repairer import BoundRepair
from metamoo.core.space import FloatVar
from metamoo.utils import pareto
from metamoo.utils.distance import calculate_crowding_distance


class Optimizer(ABC):
    """Template for population-based multi-objective minimization."""

    min_population = 2

    def __init__(self, seed=None, repairer=None, *, verbose=False, save_history=False):
        self.seed = seed
        self.generator = np.random.default_rng(self.seed)
        self.repairer = repairer
        self._default_repair = repairer is None
        self.verbose = verbose
        self.save_history = save_history
        self.history = []
        self.epoch, self.pop_size = None, None
        self.problem, self.pop = None, None
        self.fronts_indexes, self.fronts_sorted, self.archive = None, None, None
        self.nfe_per_epoch, self.nfe_counter = 0, 0

    def pre_initialization_hook(self):
        """Hook before initialization starts. Subclasses can override."""
        pass

    @property
    def initial_size(self):
        return self.pop_size

    def initialization(self):
        self.pop = self.problem.generate_population(self.initial_size)
        self.nfe_counter += len(self.pop.agents)
        if self._default_repair:
            self.repairer = BoundRepair(lb=self.problem.lb, ub=self.problem.ub)

    def post_initialization_hook(self):
        """Hook after initialization completes and before the main loop starts."""
        pass

    def pre_evolve_hook(self, epoch):
        """Hook to allow custom logic before each evolution step."""
        pass

    def post_evolve_hook(self, epoch):
        """Hook to allow custom logic after each evolution step."""
        pass

    def on_iteration_end(self, epoch):
        """Custom callback function for additional behavior within each epoch."""
        pass

    @abstractmethod
    def evolve(self, epoch):
        """Abstract method to be implemented by subclasses for evolving the population."""
        pass

    def callback(self):
        pass

    def printer(self, epoch, fronts, time_epoch=None, diversity=None, print_best_front=True):
        if print_best_front:
            bf = "Best front: \n\t" + "\n\t".join([agent.to_str() for agent in fronts[0]])
        else:
            bf = ""
        print(
            f"Epoch: {epoch}, Best front size: {len(fronts[0])}, "
            f"Time: {time_epoch:.4f} seconds, Diversity: {diversity}, {bf}"
        )

    def finalize(self):
        """Finalize and process results at the end of the optimization process."""
        pass

    def _reset_random_state(self, seed):
        root = np.random.SeedSequence(seed)
        optimizer, problem, *streams = root.spawn(6)
        self.generator = np.random.default_rng(optimizer)
        self.problem.set_seed(int(problem.generate_state(1, dtype=np.uint64)[0]))
        for name, stream in zip(("crossover", "mutator", "selector", "repairer"), streams):
            operator = getattr(self, name, None)
            if hasattr(operator, "generator"):
                explicit = getattr(operator, "seed", None)
                operator.generator = np.random.default_rng(stream if explicit is None else explicit)

    def solve(self, problem, seed=None):
        """Run from scratch and return fronts of agents ordered by Pareto rank."""
        for name, minimum in (("epoch", 1), ("pop_size", self.min_population)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.problem = problem
        self.history = []
        self.archive = self.fronts_indexes = self.fronts_sorted = None
        self.nfe_counter = self.nfe_per_epoch = 0
        if seed is None:
            seed = self.seed
        # Preserve a problem's own seed as a fallback between solves.
        problem_seed = problem.seed
        self._reset_random_state(problem_seed if seed is None else seed)
        problem.seed = problem_seed
        self.pre_initialization_hook()
        self.initialization()
        self.post_initialization_hook()
        for epoch in range(1, self.epoch + 1):
            start = time.perf_counter()
            previous = self.nfe_counter
            self.pre_evolve_hook(epoch)
            self.evolve(epoch)
            self.post_evolve_hook(epoch)
            self.nfe_per_epoch = self.nfe_counter - previous
            self.fronts_indexes, self.fronts_sorted = self.non_dominated_sorting(self.pop.agents)
            if self.save_history or problem.save_history:
                self.history.append(np.array([a.objectives for a in self.best_front]))
            self.on_iteration_end(epoch)
            if self.verbose:
                self.printer(epoch, self.fronts_sorted, time.perf_counter() - start, print_best_front=False)
        self.finalize()
        return self.fronts_sorted

    @property
    def best_front(self):
        """Use the external archive when maintained by the optimizer."""
        return self.archive if self.archive is not None else self.fronts_sorted[0]

    def update_archive(self, candidates):
        """Keep unique non-dominated objective vectors within the population budget."""
        pool = (self.archive or []) + list(candidates)
        unique = {}
        for a in pool:
            key = tuple(a.objectives)
            if key not in unique or a.cv <= unique[key].cv:
                unique[key] = a
        front = self.find_extreme_points(list(unique.values()))
        if len(front) > self.pop_size:
            front = self.sort_pop_by_crowding_distance(front)[: self.pop_size]
        self.archive = front

    def plot_pareto_front(self, objectives=(1, 2), **kwargs):
        """Plot the best front and, when available, its reference set."""
        from metamoo.visualizer.progress import ParetoFrontPlot

        return ParetoFrontPlot(**kwargs).plot(self.best_front, self.problem.tpf, objectives)

    def plot_convergence(self, reference=None, **kwargs):
        """Plot IGD for a run recorded with save_history=True."""
        from metamoo.visualizer.progress import ConvergencePlot

        if reference is None:
            reference = self.problem.tpf
        return ConvergencePlot(**kwargs).plot(self.history, reference)

    def make_agent(self, solution):
        return self.evaluate_agent(self.repair_agent(Agent(solution=solution)))

    def make_agents(self, solutions):
        """Repair and evaluate independent offspring. Count candidates, including in batch mode."""
        if (
            self._default_repair
            and all(type(b) is FloatVar for b in self.problem.bounds)
            and type(self.problem).repair_agent is Problem.repair_agent
            and type(self).repair_agent is Optimizer.repair_agent
        ):
            agents = [Agent(row) for row in np.clip(solutions, self.problem.lb, self.problem.ub)]
        else:
            agents = [self.repair_agent(Agent(row)) for row in solutions]
        if (self.problem.objectives_batch is None and self.problem.constraints_batch is None) or type(
            self
        ).evaluate_agent is not Optimizer.evaluate_agent:
            return [self.evaluate_agent(a) for a in agents]
        evaluated = self.problem.evaluate_agents(agents)
        self.nfe_counter += len(evaluated)
        return evaluated

    @staticmethod
    def non_dominated_sorting(agents: List[Agent]):
        return pareto.non_dominated_sorting(agents=agents)

    @staticmethod
    def find_extreme_points(agents: List[Agent]):
        indices = pareto.rank_agents(agents, limit=1)
        return [agents[i] for i in indices[0]] if indices else []

    def repair_agent(self, agent: Agent) -> Agent:
        """
        This function is based on optimizer's strategy and problem-specific condition
        DO NOT override this function

        Args:
            agent: The search agent

        Returns:
            The agent with correct solution that can be used to calculate objectives
        """
        agent = self.repairer.do(agent)
        # The default bound repair already applied the exact FloatVar correction.
        if (
            self._default_repair
            and type(self.problem) is Problem
            and all(type(b) is FloatVar for b in self.problem.bounds)
        ):
            return agent
        return self.problem.repair_agent(agent)

    def evaluate_agent(self, agent: Agent, counted: bool = True) -> Agent:
        if counted:
            self.nfe_counter += 1
        return self.problem.evaluate_agent(agent)

    def generate_uniform_matrix(self, lb, ub, size):
        matrix = self.generator.uniform(lb, ub, size)
        return matrix

    @staticmethod
    def select_leader(pop):
        """Select a leader (global best) from the archive based on crowding distance."""
        if len(pop) == 0:  # Raise ValueError if archive is empty
            raise ValueError("Can not calculate leader for an empty population.")
        distances = calculate_crowding_distance(pop)
        leader_index = np.argmax(distances)
        return pop[leader_index]

    @staticmethod
    def sort_pop_by_crowding_distance(pop):
        """Sort the population based on crowding distance."""
        if len(pop) == 0:  # Raise ValueError if archive is empty
            raise ValueError("Can not calculate leader for an empty population.")
        distances = calculate_crowding_distance(pop)
        sorted_index = np.argsort(distances)[::-1]
        return [pop[idx] for idx in sorted_index]

    @staticmethod
    def dominates(agent_a, agent_b) -> bool:
        if pareto.dominates(agent_a, agent_b):
            return True
        return False
