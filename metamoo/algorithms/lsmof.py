"""Large-scale optimization via indicator-based problem reformulation (He et al.)."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import unit
from metamoo.utils.volume import hypervolume


class LSMOF(NSGA2):
    """Optimize pairs of ray lengths, then refine the full population."""

    def __init__(
        self, epoch, pop_size, *, anchors=10, weight_size=30, inner=1, fraction=0.6, variation="de", **kwargs
    ):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (anchors, weight_size, inner)) or weight_size < 4:
            raise ValueError("Use positive counts and weight_size >= 4")
        if not 0 <= fraction <= 1 or variation not in ("ga", "de"):
            raise ValueError("Use fraction in [0,1] and variation ga or de")
        self.anchors, self.weight_size, self.inner = anchors, weight_size, inner
        self.fraction, self.variation = fraction, variation

    def reformulate(self):
        k = min(self.anchors, self.pop_size)
        refs = self.selector.do(self.pop.agents, rank_agents(self.pop.agents), k)
        x = Population(refs).get_solutions()
        lower, upper = self.problem.lb, self.problem.ub
        origin = np.repeat([lower, upper], k, axis=0)
        direction = unit(np.vstack((x - lower, x - upper)))
        limit = np.linalg.norm(upper - lower) / 2
        ref = self.pop.get_costs().max(0)
        archive = []

        def score(w):
            agents = self.make_agents(origin + direction * w[:, None])
            merged = archive + agents
            archive[:] = [merged[i] for i in rank_agents(merged, 1)[0]]
            p = Population(agents)
            return hypervolume(p.get_costs()[p.get_cv() == 0], ref)

        rng = self.generator
        weights = rng.uniform(0, limit, (self.weight_size, 2 * k))
        scores = np.array([score(row) for row in weights])
        for _ in range(self.inner):
            for i, row in enumerate(weights):
                ids = rng.choice(len(weights) - 1, 3, replace=False)
                a, b, c = weights[ids + (ids >= i)]
                mutant = a + rng.uniform(0.2, 0.8, len(row)) * (b - c)
                mask = rng.random(len(row)) < 0.2
                mask[rng.integers(len(row))] = True
                trial = np.clip(np.where(mask, mutant, row), 0, limit)
                value = score(trial)
                if value > scores[i]:
                    weights[i], scores[i] = trial, value
        return archive

    def evolve(self, epoch):
        if epoch <= self.fraction * self.epoch:
            new = self.reformulate()
        elif self.variation == "de":
            x = self.pop.get_solutions()
            i, j = self.mating()
            target = self.mating()[0]
            new = self.make_agents(self.mutator.batch(x[target] + 0.5 * (x[i] - x[j])))
        else:
            new = self.children(*self.mating())
        pool = self.pop.agents + new
        self.pop = Population(self.survivors(pool, rank_agents(pool, self.pop_size)))
