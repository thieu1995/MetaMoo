"""Genetic search with rank-based environmental selection."""

from metamoo.core.crossover import SBXCrossover, UniformCrossover
from metamoo.core.mutator import GaussianFlipMutator, PolynomialMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.selector import NsgaSelector
from metamoo.core.space import FloatVar
from metamoo.utils.pareto import front_indices


class GeneticOptimizer(Optimizer):
    """Shared variation pipeline. Subclasses supply environmental selection."""

    def __init__(self, epoch, pop_size, crossover=None, mutator=None, seed=None, repairer=None, **kwargs):
        super().__init__(seed, repairer, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size
        self.crossover = crossover if crossover is not None else UniformCrossover()
        self.mutator = mutator if mutator is not None else GaussianFlipMutator()

        self._auto_variation = (
            (self.crossover, self.mutator) if crossover is None and mutator is None else None
        )

    def _reset_random_state(self, seed):
        if (
            self._auto_variation is not None
            and self.crossover is self._auto_variation[0]
            and self.mutator is self._auto_variation[1]
        ):
            if self.batch_variation and all(type(b) is FloatVar for b in self.problem.bounds):
                self.crossover = SBXCrossover(self.problem.lb, self.problem.ub)
                self.mutator = PolynomialMutator(self.problem.lb, self.problem.ub)
            else:
                self.crossover = UniformCrossover()
                self.mutator = GaussianFlipMutator()
            self._auto_variation = self.crossover, self.mutator
        super()._reset_random_state(seed)

    batch_variation = True

    def pairs(self, size):
        """Two distinct uniform candidates per row."""
        n = len(self.pop.agents)
        a = self.generator.integers(n, size=size)
        b = self.generator.integers(n - 1, size=size)
        return a, b + (b >= a)

    def children(self, first, second):
        if (
            type(self.crossover) is SBXCrossover
            and type(self.mutator) is PolynomialMutator
            and type(self).offspring is GeneticOptimizer.offspring
        ):
            values = self.pop.get_solutions()
            crossed = self.crossover.batch(values[first], values[second])
            return self.make_agents(self.mutator.batch(crossed))
        if type(self).offspring is not GeneticOptimizer.offspring:
            return [self.offspring([self.pop.agents[i], self.pop.agents[j]]) for i, j in zip(first, second)]
        agents = self.pop.agents
        solutions = [
            self.mutator.do(self.crossover.do([agents[i], agents[j]])).solution for i, j in zip(first, second)
        ]
        return self.make_agents(solutions)

    def offspring(self, parents):
        child = self.mutator.do(self.crossover.do(parents))
        return self.evaluate_agent(self.repair_agent(child))


class NSGA1(GeneticOptimizer):
    """Elitist rank selection with random tie breaking on the last front."""

    selector_type = NsgaSelector

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selector = self.selector_type()

    def survivors(self, pool, fronts):
        return self.selector.do(pool, fronts, self.pop_size)

    def mating(self):
        return self.pairs(len(self.pop.agents))

    def evolve(self, epoch):
        pool = self.children(*self.mating()) + self.pop.agents
        fronts = front_indices([a.costs for a in pool], limit=self.pop_size)
        self.pop = Population(self.survivors(pool, fronts))
