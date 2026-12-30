"""Kriging-assisted two-archive search (Song et al.)."""

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.twoarch2 import TwoArch2
from metamoo.core.prototype import Agent, Population
from metamoo.utils.kriging import Kriging
from metamoo.utils.selection import normalize


class RoutedKriging:
    def __init__(self, x, f, tau):
        self.router = Kriging().fit(x, f)
        self.models = []
        k = max(2, int(np.ceil(tau * len(f))))
        for y in f.T:
            ids = y.argsort()
            self.models.append(
                [(y[part].mean(), Kriging().fit(x[part], y[part])) for part in (ids[:k], ids[-k:])]
            )

    def predict(self, x, return_std=True):
        mean = self.router.predict(x)
        std = np.zeros_like(mean)
        for j, models in enumerate(self.models):
            choice = np.abs(mean[:, j, None] - [v for v, _ in models]).argmin(1)
            for i, (_, model) in enumerate(models):
                rows = choice == i
                if rows.any():
                    if return_std:
                        m, s = model.predict(x[rows], True)
                        mean[rows, j], std[rows, j] = m.ravel(), s.ravel()
                    else:
                        mean[rows, j] = model.predict(x[rows]).ravel()
        return (mean, std) if return_std else mean


def spread(f):
    return minimum_spanning_tree(cdist(f, f, "minkowski", p=0.1)).sum()


def favors_convergence(c, d):
    if len(c) != len(d) or len(c) < 6:
        return False
    scores = np.sqrt(normalize(np.vstack((c, d))).sum(1))
    a, b = np.split(scores, 2)
    diff = np.sort(a) - np.sort(b)
    # Apply Wilcox's zero rule before SciPy selects its small-sample method.
    diff = diff[diff != 0]
    return len(diff) >= 6 and wilcoxon(diff, alternative="less").pvalue < 0.05


class KTA2(SurrogateOptimizer):
    def __init__(self, *args, tau=0.75, batch=5, phi=0.1, inner=10, **kwargs):
        super().__init__(*args, inner=inner, **kwargs)
        if not (0 < tau <= 1 and 0 < phi <= 1 and isinstance(batch, int) and batch > 0):
            raise ValueError("Use fractions in (0,1] and a positive batch")
        self.tau, self.batch, self.phi = tau, batch, phi

    def post_initialization_hook(self):
        self.selector = TwoArch2(1, self.pop_size)
        self.selector.generator = self.generator
        self.ca = self.selector.convergence(self.evaluated)
        self.da = self.selector.diversity(self.evaluated)

    def propose(self, db):
        return self.search(RoutedKriging(db.get_solutions(), db.get_costs(), self.tau), db.get_solutions())

    def search(self, model, known):
        ca, da = self.ca, self.da
        rng = self.generator
        n = self.pop_size
        for _ in range(self.inner):
            a, b = Population(ca).get_solutions(), Population(da).get_solutions()
            parents = a[rng.integers(len(a), size=n)]
            cross = self.crossover.batch(parents, b[rng.integers(len(b), size=n)])
            z = np.unique(np.vstack((a, b, cross, self.mutator.batch(parents))), axis=0)
            f = model.predict(z, return_std=False)
            pool = [Agent(x, y) for x, y in zip(z, f)]
            ca = self.selector.convergence(pool)
            da = self.selector.diversity(pool)
        novel = [pool[i] for i in unseen(z, known)]
        if not novel:
            return self.sample(1)
        ca = self.selector.convergence(novel)
        da = self.selector.diversity(novel)
        c, d = Population(ca), Population(da)
        base = Population(self.da).get_costs()
        if favors_convergence(c.get_costs(), d.get_costs()):
            selector = TwoArch2(1, n, capacity=self.batch)
            return Population(selector.convergence(ca)).get_solutions()
        if spread(d.get_costs()) < spread(base):
            _, std = model.predict(d.get_solutions(), True)
            var = (std**2).mean(1)
            ids = list(range(len(da)))
            take = []
            while ids and len(take) < self.batch:
                sample = rng.choice(ids, int(np.ceil(self.phi * len(ids))), replace=False)
                j = sample[var[sample].argmax()]
                ids.remove(j)
                take.append(j)
        else:
            f = normalize(np.vstack((base, d.get_costs())))
            gap = cdist(f[len(base) :], f, "minkowski", p=1 / f.shape[1])
            closest = gap[:, : len(base)].min(1)
            take = []
            while len(take) < min(self.batch, len(da)):
                j = closest.argmax()
                take.append(j)
                closest = np.minimum(closest, gap[:, len(base) + j])
                closest[take] = -1
        return d.get_solutions()[take]

    def evolve(self, epoch):
        trials = self.propose(Population(self.evaluated))
        kids = self.evaluate_infill(trials)
        self.ca = self.selector.convergence(self.ca + kids)
        self.da = self.selector.diversity(self.da + kids)
        self.pop = Population(self.ca)
