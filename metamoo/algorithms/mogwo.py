#!/usr/bin/env python
# Created by "Thieu" at 18:36, 17/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population


class MOGWO(Optimizer):
    def __init__(self, epoch, pop_size, seed=None, repairer=None, *args, **kwargs):
        super().__init__(seed, repairer, *args, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size

    def post_initialization_hook(self):
        self.a_max = 2
        self.update_archive(self.pop.agents)

    def updater(self, wolf_pos, alpha_pos, beta_pos, delta_pos, a):
        leaders = np.array([alpha_pos, beta_pos, delta_pos])
        A = self.generator.uniform(-a, a, leaders.shape)
        C = self.generator.uniform(0, 2, leaders.shape)
        return np.mean(leaders - A * np.abs(C * leaders - wolf_pos), axis=0)

    def evolve(self, epoch):
        a = self.a_max * (1 - epoch / self.epoch)
        children = []
        for wolf in self.pop.agents:
            leaders = self.generator.choice(self.archive, 3, replace=len(self.archive) < 3)
            position = self.updater(wolf.solution, *(agent.solution for agent in leaders), a)
            children.append(position)
        children = self.make_agents(children)
        self.update_archive(children)
        self.pop = Population(children)
