"""Weighted optimization framework (Zille et al.)."""

import numpy as np

from metamoo.algorithms._reduced import AlternatingSearch, ReducedProblem
from metamoo.algorithms.moead import MOEAD
from metamoo.core.prototype import Population
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import unit


def transform(x, w, lb, ub, method):
    if method == "multiply":
        y = x * w
    elif method == "add":
        y = x + 0.2 * (w - 1) * (ub - lb)
    else:
        y = x + (w - 1) * np.where(w > 1, ub - x, x - lb)
    return np.clip(y, lb, ub)


class WOF(AlternatingSearch):
    """Optimize weights around anchor designs and transfer to their peers."""

    engines = dict(AlternatingSearch.engines, moead=MOEAD)

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        groups=4,
        grouping="ordered",
        method="piecewise",
        anchors=None,
        weight_size=10,
        interval=10,
        inner=5,
        fraction=0.5,
        base="random",
        **kwargs,
    ):
        self.randomize = base == "random"
        super().__init__(epoch, pop_size, base="nsga3" if self.randomize else base, **kwargs)
        if (
            not all(isinstance(i, int) and i >= 1 for i in (groups, weight_size, interval, inner))
            or weight_size < 2
            or not 0 <= fraction <= 1
        ):
            raise ValueError("Invalid WOF budget")
        if anchors is not None and (not isinstance(anchors, int) or anchors < 1):
            raise ValueError("anchors must be positive")
        if grouping not in ("ordered", "consecutive", "random", "sensitivity") or method not in (
            "multiply",
            "add",
            "piecewise",
        ):
            raise ValueError("Unknown grouping or transformation")
        self.groups, self.grouping, self.method = groups, grouping, method
        self.anchors, self.weight_size = anchors, weight_size
        self.interval, self.inner, self.fraction = interval, inner, fraction
        self.selector = Nsga2Selector()

    def choose(self):
        if self.randomize:
            self.base = self.generator.choice(list(self.engines))

    def post_initialization_hook(self):
        self.choose()
        super().post_initialization_hook()

    def partition(self, a):
        x = a.solution
        if self.grouping == "sensitivity":
            labels = np.zeros(len(x), int)
            for i in range(len(x)):
                probe = x.copy()
                probe[i] *= 1.05
                labels[i] = self.make_agent(probe).costs[0] < a.costs[0]
            return labels
        indices = np.arange(len(x))
        if self.grouping == "ordered":
            indices = np.argsort(x, kind="stable")
        elif self.grouping == "random":
            self.generator.shuffle(indices)
        return indices.argsort() * min(self.groups, len(x)) // len(x)

    def representatives(self, agents):
        costs = Population(agents).get_costs()
        m = costs.shape[1]
        rays = np.vstack((np.eye(m), np.ones(m)))
        order = list(dict.fromkeys(np.dot(unit(costs), rays.T).argmax(0)))
        order += list(self.generator.permutation(np.setdiff1d(np.arange(len(costs)), order)))
        return [agents[j] for j in order[: self.anchors or m + 1]]

    def block(self):
        pool = self.pop.agents.copy()
        x = self.pop.get_solutions()
        for anchor in self.representatives(self.pop.agents):
            labels = self.partition(anchor)
            d = labels.max() + 1

            def expand(w, x0=anchor.solution, labels=labels):
                return transform(x0, w[labels], self.problem.lb, self.problem.ub, self.method)

            sub = ReducedProblem(self, np.zeros(d), np.full(d, 2.0), expand)
            self.choose()
            solver = self.engine(sub, self.inner, self.weight_size)
            solver.initialization()
            solver.post_initialization_hook()
            for i in range(1, self.inner + 1):
                solver.evolve(i)
            candidates = solver.archive or solver.pop.agents
            pool.extend(a.observation for a in candidates)
            for a in self.representatives(candidates):
                pool.extend(self.make_agents(expand(a.solution, x)))
        unique = {tuple(a.solution): a for a in pool}
        if len(unique) >= self.pop_size:
            pool = list(unique.values())
        self.pop = Population(self.selector.do(pool, rank_agents(pool, self.pop_size), self.pop_size))
        self.post_initialization_hook()

    def evolve(self, epoch):
        self.normal(epoch)
        if epoch % self.interval == 0 and epoch <= self.fraction * self.epoch:
            self.block()
