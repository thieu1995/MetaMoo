"""Choose an auxiliary constrained search by Q-learning."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.icma import ICMA, select
from metamoo.algorithms.spea2 import SPEA2
from metamoo.algorithms.trip import regional_order
from metamoo.core.prototype import Population


class CMOQLMT(ICMA, CooperativeOptimizer):
    """Learn transitions between three auxiliary tasks from transfer success."""

    def __init__(self, epoch, pop_size, *, learning=0.5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= learning <= 1:
            raise ValueError("learning must be in [0,1]")
        self.learning = learning

    @property
    def initial_size(self):
        return 4 * self.pop_size

    def post_initialization_hook(self):
        n = self.pop_size
        main, self.regional, self.free, self.indicator = [
            Population(self.pop.agents[i : i + n]) for i in range(0, 4 * n, n)
        ]
        self.pop = self.indicator
        super().post_initialization_hook()
        self.pop = main
        self.fit = SPEA2.fitness(main.get_costs(), main.get_cv())[0]
        self.free_fit = SPEA2.fitness(self.free.get_costs())[0]
        self.state = self.generator.integers(3)
        self.q = np.zeros((3, 3))
        self.actions = []

    def evolve(self, epoch):
        n = self.pop_size
        row = self.q[self.state]
        action = (
            self.generator.integers(3) if self.generator.random() > 0.9 or np.ptp(row) == 0 else row.argmax()
        )
        self.actions.append(int(action))
        enabled = range(3) if epoch <= self.learning * self.epoch else [action]
        main = self.pop.agents + self.breed(self.pop, self.fit, (n + 1) // 2)
        candidates = {}
        if 0 in enabled:
            keys = {tuple(a.costs) for a in self.pop.agents}
            difference = sum(tuple(a.costs) not in keys for a in self.regional.agents) / n
            power = np.exp(np.clip(self.epoch / 2 - epoch, -40, 40)) / max(difference, 1e-6)
            alpha = np.tanh(5 * epoch / self.epoch)
            order = regional_order(self.regional.agents, self.w, alpha, power)
            pool = self.regional.agents + self.breed(self.regional, order.argsort(), n // 2)
            candidates[0] = pool
            self.regional = Population([pool[i] for i in regional_order(pool, self.w, alpha, power)])
        if 1 in enabled:
            candidates[1] = self.free.agents + self.breed(self.free, self.free_fit, n // 2)
            self.free, self.free_fit = strength_selection(candidates[1], n)
        if 2 in enabled:
            self.constrained, self.pop = self.pop, self.indicator
            pool = self.indicator.agents + self.differential_trials(epoch)
            self.pop = self.constrained
            candidates[2] = pool
            f = Population(pool).get_costs()
            self.ideal = np.minimum(self.ideal, f.min(0))
            valid = f[Population(pool).get_cv() == 0]
            if len(valid):
                self.feasible_ideal = np.minimum(self.feasible_ideal, valid.min(0))
            self.indicator, _ = select(pool, self.w, self.ideal, self.feasible_ideal)
        combined = Population(main + candidates[action])
        fit, d = SPEA2.fitness(combined.get_costs(), combined.get_cv())
        keep = np.array(SPEA2.survivors(fit, d, n))
        reward = np.sum(keep >= len(main)) / len(candidates[action])
        row[action] += 0.8 * (reward + 0.9 * self.q[action].max() - row[action])
        self.state = action
        self.pop = Population([combined.agents[i] for i in keep])
        self.fit = fit[keep]
