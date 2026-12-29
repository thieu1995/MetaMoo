"""Genetic search with rank-based environmental selection."""

from metamoo.core.crossover import UniformCrossover
from metamoo.core.mutator import GaussianFlipMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.selector import NsgaSelector


class GeneticOptimizer(Optimizer):
    """Shared variation pipeline. Subclasses supply environmental selection."""

    def __init__(self, epoch, pop_size, crossover=None, mutator=None, seed=None, repairer=None, **kwargs):
        super().__init__(seed, repairer, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size
        self.crossover = crossover if crossover is not None else UniformCrossover()
        self.mutator = mutator if mutator is not None else GaussianFlipMutator()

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

    def evolve(self, epoch):
        parents = self.pop.agents
        children = [
            self.offspring(self.generator.choice(parents, 2, replace=False)) for _ in range(self.pop_size)
        ]
        pool = children + parents
        fronts, _ = self.non_dominated_sorting(pool)
        self.pop = Population(self.survivors(pool, fronts))
