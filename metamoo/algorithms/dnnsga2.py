"""Decision-space niching NSGA-II (Liang, Yue and Qu)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents


class DNNSGA2(NSGA2):
    """Nearest-rival tournaments and decision-space crowding."""

    def __init__(self, epoch, pop_size, *, factor=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.factor = (pop_size + 1) // 2 if factor is None else factor
        if not isinstance(self.factor, int) or not 1 <= self.factor < pop_size:
            raise ValueError("factor must be positive and below pop_size")

    def post_initialization_hook(self):
        agents = self.pop.agents
        self.survivors(agents, rank_agents(agents))

    def opponents(self, x, a):
        d = cdist(x, x)
        rivals = []
        for i in a:
            candidates = self.generator.choice(len(x) - 1, self.factor, replace=False)
            candidates += candidates >= i
            rivals.append(candidates[d[i, candidates].argmin()])
        return np.array(rivals)

    def mating(self):
        a = self.generator.integers(self.pop_size, size=2 * self.pop_size)
        b = self.opponents(self.pop.get_solutions(), a)
        win = (self.ranks[a] < self.ranks[b]) | (
            (self.ranks[a] == self.ranks[b]) & (self._crowding[a] >= self._crowding[b])
        )
        return np.where(win, a, b).reshape(2, -1)

    def survivors(self, pool, fronts):
        x = Population(pool).get_solutions()
        ranks = np.full(len(pool), len(fronts))
        objective = np.zeros(len(pool))
        decision = np.zeros(len(pool))
        for i, row in enumerate(fronts):
            ranks[row] = i
            objective[row] = calculate_crowding_distance([pool[j] for j in row])
            decision[row] = calculate_crowding_distance(x[row])
        ids = (
            np.lexsort((-decision, ranks))[: self.pop_size]
            if len(pool) > self.pop_size
            else np.arange(len(pool))
        )
        self.ranks, self._crowding = ranks[ids], objective[ids]
        return [pool[i] for i in ids]
