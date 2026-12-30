import numpy as np

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.distance import calculate_crowding_distance


class NSGA2(NSGA1):
    """Non-dominated sorting with front-local crowding distance."""

    selector_type = Nsga2Selector

    def post_initialization_hook(self):
        self._crowding = None

    def survivors(self, pool, fronts):
        """Carry crowding on the combined splitting front into the next tournament."""
        selected = super().survivors(pool, fronts)
        self._crowding = None
        if type(self) is NSGA2:
            distances = {}
            for indices in fronts:
                agents = [pool[i] for i in indices]
                distances.update(zip(agents, calculate_crowding_distance(agents)))
            self._crowding = np.array([distances[a] for a in selected])
        return selected

    def mating(self):
        """Binary rank and crowding tournaments with random ties."""
        n = len(self.pop.agents)
        fronts = self.fronts_indexes or self.non_dominated_sorting(self.pop.agents)[0]
        rank = np.empty(n, int)
        crowding = np.empty(n)
        values = self.pop.get_costs()
        for k, front in enumerate(fronts):
            rank[front] = k
            if getattr(self, "_crowding", None) is None:
                crowding[front] = calculate_crowding_distance(values[front])
        if getattr(self, "_crowding", None) is not None:
            crowding = self._crowding
        a, b = self.pairs(2 * n)
        prefer_a = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowding[a] >= crowding[b]))
        return np.where(prefer_a, a, b).reshape(2, n)
