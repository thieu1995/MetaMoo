"""Bilevel evolutionary algorithm with quadratic approximations (Sinha et al.)."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from metamoo.algorithms.nblea import NBLEA
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans


def features(x):
    x = np.atleast_2d(x)
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, i] * x[:, j]))


def fit(x, y):
    center = x.mean(0)
    span = np.ptp(x, axis=0)
    scale = np.where(span > 0, span, 1)
    weights = np.linalg.lstsq(features((x - center) / scale), y, rcond=None)[0]
    return lambda z: features((z - center) / scale) @ weights


class BLEAQII(NBLEA):
    """Use local response and optimal-value mappings, validated on nearby observations."""

    def __init__(self, epoch, pop_size, *, tolerance=1e-4, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be positive")
        self.tolerance = tolerance

    def initialize_leaders(self):
        self.trusted = []
        self.observed = []
        self.mapping_counts = dict(response=0, value=0, nested=0)
        p = self.problem
        u = self.generator.uniform(p.lb[self.upper], p.ub[self.upper], (self.pop_size, self.split))
        first = [self.search(row, None) for row in u]
        v = Population(first).get_solutions()[:, self.lower]
        _, centers = kmeans(v, max(4, self.pop_size // 10), self.generator)
        agents = [self.nested(row, np.vstack((initial, centers))) for row, initial in zip(u, v)]
        self.initial_variance = Population(agents).get_solutions().var(0).mean()
        return agents

    def nested(self, u, seed):
        agent = super().respond(u, seed)
        self.trusted.append(agent)
        self.observed.append(agent)
        self.mapping_counts["nested"] += 1
        return agent

    def local_model(self):
        pop = Population(self.observed)
        return fit(pop.get_solutions(), np.column_stack((pop.get_costs(), pop.get_constraints())))

    def by_value(self, u, v, limit):
        model = self.local_model()

        def response(x):
            return model(np.r_[u, x])[0]

        result = minimize(
            lambda x: response(x)[0],
            v,
            bounds=list(zip(self.problem.lb[self.lower], self.problem.ub[self.lower])),
            method="SLSQP",
            constraints={
                "type": "ineq",
                "fun": lambda x: np.r_[limit + self.tolerance - response(x)[1], -response(x)[2:]],
            },
            options={"maxiter": 40},
        )
        return result.x if result.success else None

    def respond(self, u, seed):
        d = self.split
        count = (d + 1) * (d + 2) // 2 + 3 * d
        pop = Population(self.trusted)
        x = pop.get_solutions()
        _, ids = np.unique(x[:, self.upper], axis=0, return_index=True)
        if len(ids) < count:
            return self.nested(u, seed)
        nearest = cdist(u[None, :], x[ids, self.upper])[0].argsort()[:count]
        idx = self.generator.permutation(ids[nearest])
        train, test = idx[d:], idx[:d]
        inputs = x[train, self.upper]
        if not ((u > inputs.min(0)) & (u < inputs.max(0))).all():
            return self.nested(u, seed)
        y = np.column_stack((x[:, self.lower], pop.get_costs()[:, 1]))
        model = fit(inputs, y[train])
        errors = ((model(x[test, self.upper]) - y[test]) ** 2).mean(0)
        prediction = model(u)[0]
        v = np.clip(prediction[:-1], self.problem.lb[self.lower], self.problem.ub[self.lower])
        kind = "response"
        m = self.problem.n_dims
        if (
            len(self.observed) >= (m + 1) * (m + 2) // 2
            and errors[-1] < self.tolerance
            and (errors[-1] <= errors[:-1].mean() or self.generator.random() < 0.25)
        ):
            candidate = self.by_value(u, v, prediction[-1])
            if candidate is not None:
                v = candidate
                kind = "value"
        if kind == "response" and errors[:-1].mean() >= self.tolerance:
            return self.nested(u, v)
        trial = self.evaluate([np.r_[u, v]], 0)[0]
        self.observed.append(trial)
        self.mapping_counts[kind] += 1
        g = Population([trial]).get_constraints()[0, self.cut :]
        if (g > 0).any() or (kind == "value" and trial.costs[1] > prediction[-1] + self.tolerance):
            return self.nested(u, v)
        return trial

    def evolve(self, epoch):
        super().evolve(epoch)
        if self.pop.get_solutions().var(0).mean() <= 1e-4 * self.initial_variance:
            trusted = Population(self.trusted)
            x = trusted.get_solutions()[:, self.upper]
            model = fit(x, trusted.get_costs()[:, 0])
            result = minimize(
                lambda u: model(u)[0],
                self.leader.solution[self.upper],
                method="SLSQP",
                bounds=list(zip(self.problem.lb[self.upper], self.problem.ub[self.upper])),
            )
            if result.success:
                trial = self.nested(result.x, self.leader.solution[self.lower])
                self.replace(self.pop.agents, [trial], 0)
                self.leader = self.pop.agents[self.order(self.pop.agents, 0)[0]]
                self.archive = [self.leader]
