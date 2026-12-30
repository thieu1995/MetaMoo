"""Multistage evolutionary algorithm (Tian et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.utils.pareto import rank_agents


def stage(fronts, spacing):
    if len(fronts) > 1:
        return 1
    return 2 if spacing.min() < spacing.max() / 2 else 3


def diversity(d):
    pair = np.partition(d, 1, axis=-1)[..., :2]
    return pair[..., 0] + 0.01 * pair[..., 1]


class MSEA(GeneticOptimizer):
    """Sequential updates using three population-dependent stages."""

    min_population = 3

    def post_initialization_hook(self):
        self.stage_counts = np.zeros(3, int)

    def evolve(self, epoch):
        agents = self.pop.agents
        fronts = rank_agents(agents)
        f = self.pop.get_costs()
        low = f[fronts[0]].min(0)
        span = np.ptp(f[fronts[0]], axis=0)
        scale = np.where(span > 0, span, 1)
        x = (f - low) / scale
        d = cdist(x, x)
        np.fill_diagonal(d, np.inf)
        for _ in range(self.pop_size):
            gaps = diversity(d)
            mode = stage(fronts, gaps)
            self.stage_counts[mode - 1] += 1
            convergence = x.sum(1)
            if mode == 1:
                order = [i for row in fronts for i in sorted(row, key=convergence.__getitem__)]
                i, j = tournaments(self.generator, np.argsort(order), 2)
            else:
                i = gaps.argmax() if mode == 2 else tournaments(self.generator, convergence, 1)[0]
                j = tournaments(self.generator, -gaps, 1)[0]
            child = self.offspring([agents[i], agents[j]])
            y = (child.costs - low) / scale
            distances = np.linalg.norm(x - y, axis=1)
            if any(agents[k].cv == child.cv for k in np.flatnonzero(distances == 0)):
                continue
            extended = rank_agents(agents + [child])
            if len(agents) not in extended[0]:
                continue
            mode = stage(extended, gaps)
            if mode == 1:
                q = max(extended[-1], key=convergence.__getitem__)
            else:
                q = gaps.argmin() if mode == 2 else distances.argmin()
                if mode == 3 and y.sum() > convergence[q]:
                    continue
            distances[q] = np.inf
            if mode == 1 or diversity(distances) >= gaps[q]:
                agents[q] = child
                x[q] = y
                d[q, :] = d[:, q] = distances
                fronts = rank_agents(agents)
