import numpy as np

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.distance import calculate_crowding_distance


class NSGA2(NSGA1):
    """Non-dominated sorting with front-local crowding distance."""

    selector_type = Nsga2Selector

    def mating(self):
        """Binary rank and crowding tournaments with random ties."""
        n = len(self.pop.agents)
        fronts = self.fronts_indexes or self.non_dominated_sorting(self.pop.agents)[0]
        rank = np.empty(n, int)
        crowding = np.empty(n)
        values = self.pop.get_costs()
        for k, front in enumerate(fronts):
            rank[front] = k
            crowding[front] = calculate_crowding_distance(values[front])
        a, b = self.pairs(2 * n)
        prefer_a = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowding[a] >= crowding[b]))
        return np.where(prefer_a, a, b).reshape(2, n)
