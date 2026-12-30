"""Multi-stage knowledge guidance for sparse decision masks (Ding et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.pmmoea import truncate
from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


class MSKEA(SparseEA):
    """Progress from exploratory variable scores to cumulative mask statistics."""

    def select(self, pool, epoch):
        fronts = rank_agents(pool, self.pop_size)
        f = Population(pool).get_costs()
        span = np.ptp(f[fronts[0]], axis=0)
        scaled = (f - f[fronts[0]].min(0)) / np.where(span > 0, span, 1)
        ids, _ = truncate(scaled, fronts, self.pop_size)
        self.pop = Population([pool[i] for i in ids])
        self.cv = self.pop.get_cv()
        self.ranks, self.scores = scores_from_fronts(self.pop.get_costs(), rank_agents(self.pop.agents))

    def post_initialization_hook(self):
        self.votes = np.zeros_like(self.fitness)
        self.seen = 0
        self.budget = self.nfe_counter + self.epoch * self.pop_size

    def vote(self, elite):
        self.votes = (self.votes * self.seen + elite.sum(0)) / (self.seen + len(elite))
        self.seen += len(elite)

    def masks(self, a, b, progress):
        rng = self.generator
        child = self.mask[a].copy()
        diff = child != self.mask[b]
        if progress < 0.618:
            self.fitness *= 1 + (1 - self.votes) * np.sqrt(progress)
            self.fitness /= max(self.fitness.max(), 1e-15)
        if progress >= 0.618 or (progress >= 0.618**2 and rng.random() < 0.5):
            vary = diff | (rng.random(child.shape) < 1 / child.shape[1])
            return np.where(vary, rng.random(child.shape) < self.votes, child)
        elite = self.ranks == 0
        variability = self.pop.get_solutions()[elite].std(0, ddof=int(elite.sum() > 1))
        variability[self.binary] = self.mask[elite][:, self.binary].sum(0)
        use_variation = rng.random() < 1 - progress
        for row, allowed in zip(child, diff):
            self.flip(row, allowed)
            if use_variation:
                ids = np.flatnonzero(row != (variability > 0))
                if len(ids):
                    add = rng.random() < 0.5
                    score = variability[ids] * (-1 if add else 1)
                    row[ids[tournaments(rng, score, 1)[0]]] = add
            else:
                self.flip(row, np.ones_like(row))
        return child

    def evolve(self, epoch):
        self.vote(self.mask[self.ranks == 0])
        a, b = self.mating()
        values, _ = self.vary(self.values[a], self.values[b])
        mask = self.masks(a, b, self.nfe_counter / self.budget)
        trials = self.make_agents(values * mask)
        pool = self.pop.agents + trials
        genes = dict(zip(pool, zip(np.vstack((self.values, values)), np.vstack((self.mask, mask)))))
        self.keep(pool, genes, epoch)
