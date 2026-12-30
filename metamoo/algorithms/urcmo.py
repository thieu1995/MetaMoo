"""Constrained coevolution guided by front relationships."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.nsde import NSDE
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents


def relationship(primary, helper, beta):
    a = primary.get_costs()[rank_agents(primary.agents, 1)[0]]
    ids = front_indices(helper.get_costs(), 1)[0]
    feasible = helper.get_cv()[ids] == 0
    if feasible.all():
        return "transfer"
    if not feasible.any():
        return "pbest"
    joint = np.vstack((a, helper.get_costs()[ids]))
    fraction = np.count_nonzero(np.asarray(front_indices(joint, 1)[0]) < len(a)) / len(a)
    return "transfer" if fraction > beta else "pbest" if fraction < 1 - beta else "mixed"


class URCMO(CCMO):
    min_population = 4

    def __init__(self, *args, warmup=10000, beta=0.9, p=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(warmup, int) or warmup < 0 or not 0.5 <= beta <= 1 or not 0 < p <= 1:
            raise ValueError("Invalid warmup, beta or elite fraction")
        self.warmup, self.beta, self.p = warmup, beta, p

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.mode = None
        self.success = []

    def differential(self, pop, k, method):
        rng = self.generator
        n = self.pop_size
        ids = rng.permutation(n)[:k]
        x = pop.get_solutions()
        target = x[ids]
        other = self.pop.get_solutions()
        if method == "transfer":
            cr = rng.choice([0.1, 0.2, 1.0], (k, 1))
            mask = rng.random(target.shape) < cr
            mask[np.arange(k), rng.integers(target.shape[1], size=k)] = True
            return self.make_agents(np.where(mask, other[rng.integers(n, size=k)], target))
        a, b, c = x[NSDE.donor_indices(self, n)[:, ids]]
        scale = rng.choice([0.6, 0.8, 1.0], (k, 1))
        if method == "pbest":
            elite = self.primary_scores.argsort()[: max(2, round(n * self.p))]
            shift = scale * (other[rng.choice(elite, k)] - target)
        else:
            shift = rng.random((k, 1)) * (a - target)
        z = target + shift + scale * (b - c)
        lo, hi = self.problem.lb, self.problem.ub
        z = np.where(z < lo, (lo + target) / 2, np.where(z > hi, (hi + target) / 2, z))
        return self.make_agents(z)

    def evolve(self, epoch):
        n = self.pop_size
        k = n // 2
        if self.mode is None and self.nfe_counter >= self.warmup:
            self.mode = relationship(self.pop, self.helper, self.beta)
            if self.mode == "transfer" and self.success:
                data = np.array(self.success)
                std = data.std(0)
                quality = np.divide(data.mean(0), std, out=np.zeros(4), where=std > 0)
                if quality[2] < quality[3]:
                    self.mode = "pbest"
        groups = [
            self.breed(self.pop, self.primary_scores, k, "ga"),
            self.differential(self.pop, n - k, "random"),
        ]
        if self.mode == "pbest":
            groups.append(self.differential(self.helper, n, "pbest"))
        else:
            g = n // 3 if self.mode == "mixed" else k
            groups.append(self.breed(self.helper, self.helper_scores, g, "ga"))
            groups.append(self.differential(self.helper, g if self.mode == "mixed" else n - g, self.mode))
            if self.mode == "mixed":
                groups.append(self.differential(self.helper, n - 2 * g, "pbest"))
        kids = [a for group in groups for a in group]
        pool = self.pop.agents + kids
        self.pop, self.primary_scores = strength_selection(pool, n, Population(pool).get_cv())
        self.helper, self.helper_scores = strength_selection(self.helper.agents + kids, n)
        if self.mode is None:
            survived = set(self.pop.agents)
            self.success.append([len(survived.intersection(group)) for group in groups])
