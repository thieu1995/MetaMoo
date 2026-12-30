"""Run a MetaMoo search over reduced coordinates while evaluating expanded designs."""

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.algorithms.nsga3 import NSGA3
from metamoo.algorithms.smpso import SMPSO
from metamoo.core.optimizer import Optimizer
from metamoo.core.problem import Problem
from metamoo.core.prototype import Population
from metamoo.core.space import FloatVar
from metamoo.utils.pareto import rank_agents


class ReducedProblem(Problem):
    """Keep the original observation next to each coefficient vector."""

    def __init__(self, outer, lb, ub, expand):
        self.outer = outer
        self.expand = expand
        super().__init__(FloatVar(lb, ub), n_objs=outer.problem.n_objs, directions=outer.problem.directions)

    @property
    def constrained(self):
        return self.outer.problem.constrained

    def evaluate_agent(self, agent):
        full = self.outer.make_agent(self.expand(agent.solution))
        agent.observation = full
        agent.objectives = full.objectives
        agent.violations = full.violations
        agent.feasible = full.feasible
        agent.objective_signs = full.objective_signs
        return agent


class AlternatingSearch(Optimizer):
    """Maintain a continuous base optimizer and run occasional reduced searches."""

    engines = {"nsga2": NSGA2, "nsga3": NSGA3, "smpso": SMPSO}

    def __init__(self, epoch, pop_size, *, base="nsga3", **kwargs):
        super().__init__(**kwargs)
        if base not in self.engines:
            raise ValueError("base must be nsga2, nsga3 or smpso")
        self.epoch, self.pop_size, self.base = epoch, pop_size, base

    def engine(self, problem, steps, size):
        solver = self.engines[self.base](steps, size)
        solver.problem = problem
        seed = problem.seed
        solver._reset_random_state(int(self.generator.integers(2**32)))
        problem.seed = seed
        return solver

    def post_initialization_hook(self):
        self.outer = self.engine(self.problem, self.epoch, self.pop_size)
        self.outer.repairer = self.repairer
        self.outer._default_repair = self._default_repair
        self.outer.pop = self.pop
        self.outer.post_initialization_hook()
        self.archive = self.outer.archive

    def normal(self, epoch):
        self.outer.fronts_indexes = None
        start = self.outer.nfe_counter
        self.outer.evolve(epoch)
        self.nfe_counter += self.outer.nfe_counter - start
        self.pop = self.outer.pop
        self.archive = self.outer.archive

    def merge(self, agents):
        if self.base == "smpso":
            self.outer.update_archive(agents)
            self.archive = self.outer.archive
        else:
            pool = self.pop.agents + agents
            self.pop = Population(self.outer.survivors(pool, rank_agents(pool, self.pop_size)))
            self.outer.pop = self.pop

    def optimize(self, problem, steps, size):
        solver = self.engine(problem, steps, size)
        solver.initialization()
        solver.post_initialization_hook()
        for step in range(steps + 1):
            if step:
                solver.evolve(step)
            self.merge([a.observation for a in (solver.archive or solver.pop.agents)])
        return solver
