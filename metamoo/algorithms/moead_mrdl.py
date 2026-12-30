"""Online geometrical diversity assessment in MOEA/D."""

import numpy as np

from metamoo.algorithms.moead import MOEAD
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.utils.selection import unit


def relative_loss(old, new, directions):
    lines = unit(np.asarray(directions))

    def distances(points):
        residual = points[:, None, :] - np.dot(points, lines.T)[:, :, None] * lines
        return np.linalg.norm(residual, axis=-1)

    a = distances(old)
    b = distances(new[None, :])
    ratios = np.divide(a, b, out=np.where(a > 1e-12, np.inf, 1.0), where=b > 1e-12)
    return ratios.max(axis=1)


def forecast(history, window):
    sums = np.r_[0.0, np.cumsum(history)]
    end = np.arange(1, len(sums))
    start = np.maximum(end - window, 0)
    means = (sums[end] - sums[start]) / (end - start)
    if len(means) == 1:
        return means[0]
    y = np.log(np.maximum(means, 1e-12))
    slope, intercept = np.polyfit(end, y, 1)
    return np.exp(np.clip(intercept + slope * len(sums), -700, 700))


class MOEADMRDL(MOEAD):
    """Adjust variation from the observed trend of accepted diversity losses."""

    def __init__(self, epoch, pop_size, *, gamma=20, window=10, n_neighbors=None, **kwargs):
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, **kwargs)
        if not 0 < gamma < np.inf or not isinstance(window, int) or window < 1:
            raise ValueError("Invalid loss cap or moving average length")
        self.gamma, self.window = gamma, window

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.eta_c, self.noise = 20.0, 0.0
        self.losses = []
        self.sbx = SBXCrossover(self.problem.lb, self.problem.ub, 1.0, self.eta_c, self.generator)
        self.polynomial = PolynomialMutator(self.problem.lb, self.problem.ub, seed=self.generator)

    def adapt(self, observed):
        if observed is None and not self.losses:
            return
        loss = self.losses[-1] if observed is None else observed
        if self.losses:
            diff = loss - forecast(self.losses, self.window)
            self.eta_c = max(2, self.eta_c - 2) if diff > 0 else self.eta_c + 2
            self.noise = max(0, diff / 2)
        self.losses.append(loss)

    def select(self, children):
        directions = []
        accepted = []
        for i in self.generator.permutation(self.pop_size):
            child = children[i]
            neighbors = self.neighbors[i]
            old = self.scalarize(self.costs[neighbors], neighbors)
            eligible = neighbors[self.scalarize(child.costs, neighbors) < old]
            if not len(eligible):
                continue
            diffs = self.costs[eligible] - child.costs
            nearest = np.linalg.norm(diffs, axis=1).argmin()
            if directions:
                ratios = relative_loss(self.costs[eligible], child.costs, directions)
                if ratios.max() > self.gamma:
                    continue
                accepted.append(ratios[nearest])
            directions.append(diffs[nearest])
            j = eligible[nearest]
            self.pop.agents[j] = child
            self.costs[j] = child.costs
        self.adapt(np.mean(accepted) if accepted else None)

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        mates = np.array([self.generator.choice(b, 2) for b in self.neighbors])
        self.sbx.eta = self.eta_c
        offspring = self.polynomial.batch(self.sbx.batch(x[mates[:, 0]], x[mates[:, 1]]))
        offspring += self.generator.normal(0, self.noise, offspring.shape)
        children = self.make_agents(offspring)
        self.ideal = np.minimum(self.ideal, np.min([a.costs for a in children], axis=0))
        self.select(children)
        self.update_archive(children)
