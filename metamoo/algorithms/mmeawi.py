"""Decision-weighted indicator search (Li et al.)."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.commea import spacing
from metamoo.algorithms.ibea import IBEA, additive_epsilon
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def separation(x, k):
    dist = spacing(x, k)
    return dist / max(dist.mean(), 1e-15)


def weighted_survivors(x, f, size, kappa, progress):
    span = np.ptp(x, axis=0)
    width = np.exp(np.log(span).mean() - progress) / len(x) if (span > 0).all() else 0
    kernel = -0.5 * (cdist(x, x) / max(width, 1e-15)) ** 2
    ind = additive_epsilon(f)
    scale = np.abs(ind).max(0)
    loss = -(ind / np.where(scale > 0, scale, 1)) / kappa
    np.fill_diagonal(loss, -np.inf)
    keep = np.arange(len(x))
    while len(keep) > size:
        idx = np.ix_(keep, keep)
        scores = logsumexp(loss[idx], axis=0)
        w = kernel[idx]
        weighted = logsumexp(w + scores, axis=1) + logsumexp(w, axis=1)
        keep = np.delete(keep, weighted.argmax())
    return keep


class MMEAWI(IBEA):
    """Weight indicator loss and maintain a double-neighbor archive."""

    def refresh(self, trials):
        pool = (self.archive or []) + trials
        front = [pool[i] for i in rank_agents(pool, 1)[0]]
        while True:
            p = Population(front)
            dist = separation(p.get_solutions(), 5) + separation(p.get_costs(), 5)
            if len(front) <= self.pop_size:
                break
            front.pop(dist.argmin())
        self.archive = front
        self.anchor = front[dist.argmax()]

    def post_initialization_hook(self):
        self.refresh(self.pop.agents)

    def evolve(self, epoch):
        n = max(1, (self.pop_size + 5) // 10)
        if (epoch - 1) / self.epoch >= 0.4 and self.generator.random() < 0.5:
            group = [a for a in self.archive + self.pop.agents if a is not self.anchor]
            group.sort(key=lambda a: np.linalg.norm(a.solution - self.anchor.solution))
            ids = self.generator.choice(min(len(group), 2 * n), n, replace=False)
            trials = [self.offspring([self.anchor, group[i]]) for i in ids]
        else:
            score = -separation(self.pop.get_solutions(), self.pop_size // 2)
            parents = tournaments(self.generator, score, 2 * n)
            trials = self.children(*parents.reshape(2, -1))
        p = Population(self.pop.agents + trials)
        ids = weighted_survivors(
            p.get_solutions(), p.get_costs(), self.pop_size, self.kappa, epoch / self.epoch
        )
        self.pop = Population([p.agents[i] for i in ids])
        self.refresh(trials)
