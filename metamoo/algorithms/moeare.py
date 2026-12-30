"""Robustness enhancement through repeated archive probes (He et al.)."""

from dataclasses import dataclass

import numpy as np

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.algorithms.maoeacss import angular_matrix
from metamoo.core.prototype import Agent, Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


@dataclass
class Record:
    agent: Agent
    labels: list
    totals: list


def modal_selection(records):
    """Favor persistent low-sum solutions, filling unclaimed directions in rounds."""
    age = np.array([len(r.labels) for r in records])
    horizon = min(30, age.mean())
    penalty = np.mean([np.sum(np.asarray(r.totals) - min(r.totals)) for r in records])
    score = np.array([np.mean(r.totals) for r in records]) + penalty * np.maximum(0, 1 - age / horizon)
    used = set()
    selected = {}
    while True:
        candidates = {}
        for i, r in enumerate(records):
            if i in selected:
                continue
            free = [j for j in r.labels if j not in used]
            if free:
                j = np.bincount(free).argmax()
                if j not in candidates or score[i] < score[candidates[j]]:
                    candidates[j] = i
        if not candidates:
            return [records[i].agent for i in selected]
        used.update(candidates)
        selected.update({i: j for j, i in candidates.items()})


class MOEARE(RankedGA):
    """Nominal evaluations paired with disturbed selection and a temporal archive."""

    def __init__(self, epoch, pop_size, *, alpha=1.5, radius=0.05, interest=20, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < alpha < np.inf or not 0 <= radius <= 1 or not isinstance(interest, int) or interest < 1:
            raise ValueError("Use positive alpha and interest, radius in [0,1]")
        self.alpha, self.radius, self.interest = alpha, radius, interest

    def perturb(self, x):
        span = self.problem.ub - self.problem.lb
        return x + self.generator.uniform(-self.radius, self.radius, x.shape) * span

    def observe(self, agent, f, record=None):
        label = np.argmax(unit(self.weights) @ unit(f - self.ideal))
        if record is None:
            record = Record(agent, [], [])
        record.labels.append(label)
        record.totals.append(f.sum())
        return record

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.ideal = f.min(0)
        self.ranks, self.scores = scores_from_fronts(f, rank_agents(self.pop.agents))
        self.cv = self.pop.get_cv()
        self.records = [self.observe(a, a.costs) for a in self.pop.agents]

    def interesting(self, f):
        d = angular_matrix(f)
        scale = np.maximum(np.abs(f), 1e-12)
        asf = ((f - self.ideal) / scale).max(1) * scale.sum(1)
        ids = np.arange(len(f))
        while len(ids) > self.interest:
            i, j = np.unravel_index(d[np.ix_(ids, ids)].argmin(), (len(ids), len(ids)))
            ids = np.delete(ids, i if asf[ids[i]] >= asf[ids[j]] else j)
        return ids

    def evolve(self, epoch):
        pool = self.pop.agents + self.children(*self.mating())
        self.ideal = np.minimum(self.ideal, Population(pool).get_costs().min(0))
        all_agents = pool + [r.agent for r in self.records]
        probes = self.make_agents(self.perturb(Population(all_agents).get_solutions()))
        trials = probes[: len(pool)]
        f = Population(trials).get_costs()
        ranks, scores = scores_from_fronts(f, rank_agents(trials))
        keep = np.lexsort((-scores, ranks))[: self.pop_size]
        self.pop = Population([pool[i] for i in keep])
        self.ranks, self.scores = ranks[keep], scores[keep]
        self.cv = Population(trials).get_cv()[keep]
        indices = keep[self.interesting(f[keep])]
        cutoff = self.alpha * np.abs(f[indices] - self.ideal).sum(1).max()
        self.records = [
            self.observe(r.agent, a.costs, r)
            for r, a in zip(self.records, probes[len(pool) :])
            if np.abs(a.costs - self.ideal).sum() <= cutoff
        ]
        self.records.extend(self.observe(pool[i], f[i]) for i in indices)
        if epoch == self.epoch:
            self.pop = Population(modal_selection(self.records))
