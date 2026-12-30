"""Two-stage constrained search with adaptive references."""

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms.armoea import ARMOEA
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Agent, Population


def unrestricted(agents):
    return Population([Agent(i, a.costs) for i, a in enumerate(agents)])


class CTSEA(ARMOEA):
    def post_initialization_hook(self):
        self.reserve = self.pop
        self.pop = unrestricted(self.reserve.agents)
        super().post_initialization_hook()
        self.pop = self.reserve

    def evolve(self, epoch):
        n = self.pop_size
        if epoch <= self.epoch // 2:
            original = self.pop
            self.pop = unrestricted(original.agents)
            parents = self.mating()
            self.pop = original
            children = self.children(*parents)
            self.adapt(unrestricted(children))
            pool = original.agents + children
            union = list(dict.fromkeys(self.reserve.agents + pool))
            self.reserve, _ = strength_selection(union, n, Population(union).get_cv())
            self.select(unrestricted(pool).agents)
            self.pop = Population([pool[a.solution] for a in self.pop.agents])
        else:
            if epoch == self.epoch // 2 + 1:
                self.pop = self.reserve
            score, _ = SPEA2.fitness(self.pop.get_costs(), self.pop.get_cv())
            pool = self.pop.agents + self.children(*tournaments(self.generator, score, 2 * n).reshape(2, n))
            self.pop, _ = strength_selection(pool, n, Population(pool).get_cv())
