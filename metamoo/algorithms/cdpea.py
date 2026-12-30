"""Constrained dual-population evolutionary algorithm (Ming et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def regional_penalty(x, cv, region, exponent):
    result = x.copy()
    if cv.max() > 0:
        for k in np.unique(region):
            group = region == k
            ids = group & (cv > 0)
            penalty = (cv[ids] / cv.max()) ** exponent
            result[ids] += penalty[:, None] * (x[group].max(0) - x[ids])
    return result


def blend(dominance, x, penalized, region, weights, size, alpha):
    strength = dominance.sum(1)
    raw = dominance.T @ strength
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    k = int(np.sqrt(len(x))) - 1
    space = np.partition(d, k, axis=1)[:, k]
    lost = np.zeros(len(x), bool)
    if (raw == 0).sum() > size:
        lost = raw == 0
        lost[SPEA2.survivors(raw, d, size)] = False
    convergence = np.lexsort((-space, lost, raw)).argsort()
    depth = np.zeros(len(x), int)
    for j in np.unique(region):
        ids = np.flatnonzero(region == j)
        depth[ids] = (penalized[ids] @ weights[j]).argsort(kind="stable").argsort()
    diversity = np.lexsort((-space, depth)).argsort()
    return alpha * convergence + (1 - alpha) * diversity


class CDPEA(GeneticOptimizer):
    """Adaptive balance of convergence, diversity and feasibility."""

    def post_initialization_hook(self):
        self.auxiliary = Population(self.pop.agents.copy())
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)

    def select(self, agents, step, strict):
        pool = Population(agents)
        f, cv = pool.get_costs(), pool.get_cv()
        x = f - f.min(0)
        w = unit(self.weights)
        region = np.dot(x, w.T).argmax(1)
        if strict:
            transformed = x.copy()
            bad = cv > 0
            worst = x.max(0)
            transformed[bad] = worst + cv[bad, None] * w[(w @ worst).argmax()]
            relation = np.where(cv[:, None] == cv, dominance_matrix(x), cv[:, None] < cv)
        else:
            log_power = (self.epoch + 1) / 2 - step - np.log(max(self.gamma, 1e-6))
            transformed = regional_penalty(x, cv, region, np.exp(np.clip(log_power, -40, 40)))
            relation = dominance_matrix(transformed)
        alpha = np.tanh(5 * step / (self.epoch + 1))
        score = blend(relation, x, transformed, region, self.weights, self.pop_size, alpha)
        return Population([agents[i] for i in np.argsort(score, kind="stable")[: self.pop_size]])

    def evolve(self, epoch):
        known = set(map(tuple, self.pop.get_costs()))
        self.gamma = np.mean([tuple(f) not in known for f in self.auxiliary.get_costs()])
        main, aux = self.pop.agents.copy(), self.auxiliary.agents.copy()
        self.generator.shuffle(main)
        self.generator.shuffle(aux)
        main = self.select(main, epoch, True).agents
        aux = self.select(aux, epoch, False).agents
        self.pop = Population(main + aux)
        order = np.tile(np.arange(self.pop_size), 2)
        parents = tournaments(self.generator, order, 2 * self.pop_size)
        children = self.children(*parents.reshape(2, -1))
        self.pop = self.select(main + children, epoch + 1, True)
        self.auxiliary = self.select(aux + children, epoch + 1, False)
