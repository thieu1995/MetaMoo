"""Detect and escape stagnation under constraints."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import MOEAD
from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.core.prototype import Population
from metamoo.utils.selection import normalize


class MOEADDAE(MOEADDRA):
    """Three-stage adaptive constraint relaxation with a temporary population."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, check_period=10, n_neighbors=None, max_replacements=2, **kwargs):
        if not isinstance(check_period, int) or check_period < 1:
            raise ValueError("check_period must be positive")
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 4) // 5)
        super().__init__(
            epoch, pop_size, n_neighbors=n_neighbors, max_replacements=max_replacements, **kwargs
        )
        self.check_period = check_period

    def post_initialization_hook(self):
        super().post_initialization_hook()
        cv = self.pop.get_cv()
        self.phase = "detect"
        self.elapsed = 0
        self.backup = None
        self.previous_cv = cv.sum()
        self.max_cv = cv.max()
        self.epsilon = self.max_cv * max(1, self.pop.get_constraints().shape[1])
        self.mix = self.mixing(cv)
        self.average = self.mean_score()
        self.feasible_archive = []
        self.save_feasible(self.pop.agents)

    def save_feasible(self, children):
        candidates = self.feasible_archive + [a for a in children if a.cv <= 0]
        if not candidates:
            self.archive = None
            return
        pool = self.find_extreme_points(list({tuple(a.costs): a for a in candidates}.values()))
        if len(pool) > self.pop_size:
            if self.problem.n_objs == 2:
                pool = self.sort_pop_by_crowding_distance(pool)[: self.pop_size]
            else:
                x = normalize(np.array([p.costs for p in pool]))
                d = cdist(x, x)
                np.fill_diagonal(d, np.inf)
                k = min(3, len(pool) - 1) - 1
                radius = np.partition(d, k, axis=1)[:, k].mean()
                ratios = np.minimum(1, d / max(radius, 1e-12))
                idx = self.generator.permutation(len(pool))
                while len(idx) > self.pop_size:
                    idx = np.delete(idx, ratios[np.ix_(idx, idx)].prod(axis=1).argmin())
                pool = [pool[i] for i in idx]
        self.feasible_archive = self.archive = pool

    def mean_score(self):
        return max(1e-12, self.scalarize(self.costs, np.arange(self.pop_size)).mean())

    def mixing(self, cv):
        floor = 1 - max(1, self.epsilon) ** (-3 / self.epoch)
        return max(floor, np.mean(cv <= 0))

    def compete(self, child, indices, backup=False):
        agents = self.backup if backup else self.pop.agents
        mix = 1 / self.pop_size if backup else self.mix
        count = 0
        for j in indices:
            old = agents[j]
            before = self.scalarize(old.costs, j)
            after = self.scalarize(child.costs, j)
            if backup or max(old.cv, child.cv) > self.epsilon:
                before = mix * before + (1 - mix) * self.average * old.cv
                after = mix * after + (1 - mix) * self.average * child.cv
            if after < before:
                agents[j] = child.copy()
                count += 1
                if not backup:
                    self.costs[j] = child.costs
                    improvement = (before - after) / max(before, 1e-12)
                    self.utility[j] = (
                        min(1, 0.95 + 50 * improvement * self.utility[j]) if improvement < 0.001 else 1
                    )
                if count == self.max_replacements:
                    break

    def transition(self):
        self.elapsed += 1
        cv = self.pop.get_cv()
        self.mix = self.mixing(cv)
        feasible = np.mean(cv <= 0)
        check = self.elapsed % self.check_period == 0
        stable = False
        if check:
            stable = abs(cv.sum() - self.previous_cv) / (cv.sum() + 1e-10) < 1e-5
            self.average = self.mean_score()
            self.previous_cv = cv.sum()
        if self.phase == "escape":
            if stable:
                self.phase = "recover"
                self.pop = Population(self.backup)
                self.backup = None
                self.costs = self.pop.get_costs()
                self.ideal = self.costs.min(axis=0)
                cv = self.pop.get_cv()
                self.epsilon = self.max_cv = cv.max()
                self.mix = self.mixing(cv)
                self.average = self.mean_score()
        elif self.phase == "detect" and (feasible >= 0.95 or (stable and cv.sum() > 0.1 * self.max_cv)):
            self.phase = "escape"
            self.elapsed = 0
            self.previous_cv = cv.sum()
            self.epsilon = np.inf
            self.backup = [a.copy() for a in self.pop.agents]
        elif feasible < 0.95:
            self.epsilon *= 1 - self.mix
        else:
            self.epsilon = self.max_cv

    def evolve(self, epoch):
        children = []
        for _ in range(5):
            chosen = self.allocate()
            self.visits[chosen] += 1
            for i in chosen:
                indices = self.mating_pool(i)
                child = MOEAD.propose(self, i, indices)
                self.ideal = np.minimum(self.ideal, child.costs)
                self.compete(child, indices)
                if self.phase == "escape":
                    self.compete(child, self.generator.permutation(indices), True)
                children.append(child)
        self.transition()
        self.save_feasible(children)
