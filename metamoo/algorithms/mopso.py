#!/usr/bin/env python
# Created by "Thieu" at 15:27, 17/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population


class MOPSO(Optimizer):
    def __init__(
        self, epoch, pop_size, inertia_weight=0.5, c1=1.5, c2=1.5, seed=None, repairer=None, *args, **kwargs
    ):
        super().__init__(seed, repairer, *args, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size
        self.inertia_weight = inertia_weight  # Fixed inertia
        self.c1 = c1
        self.c2 = c2  # Cognitive and social coefficients

    def post_initialization_hook(self):
        # Initialize velocities randomly
        self.vec_bound = (self.problem.ub - self.problem.lb) * 0.1
        self.velocities = self.generate_uniform_matrix(
            -self.vec_bound, self.vec_bound, size=(self.pop_size, self.problem.n_dims)
        )

        # Initialize personal bests (pBest) and archive (initialized as the non-dominated solutions)
        self.pop_local = self.pop.copy()
        self.update_archive(self.pop.agents)

    def choose_leaders(self):
        return self.archive

    def perturbation(self, velocity):
        return 0

    def update_personal_best(self, leaders, best, candidate):
        if self.dominates(candidate, best):
            return candidate
        return best

    def evolve(self, epoch):
        leaders = self.choose_leaders()
        if not leaders:
            raise ValueError("Must select at least one leader")
        children = []
        for i, particle in enumerate(self.pop.agents):
            leader = leaders[self.generator.integers(len(leaders))]
            best = self.pop_local.agents[i]
            r1, r2 = self.generator.random((2, self.problem.n_dims))
            velocity = (
                self.inertia_weight * self.velocities[i]
                + self.c1 * r1 * (best.solution - particle.solution)
                + self.c2 * r2 * (leader.solution - particle.solution)
            )
            self.velocities[i] = np.clip(velocity, -self.vec_bound, self.vec_bound)
            children.append(particle.solution + self.velocities[i] + self.perturbation(velocity))
        children = self.make_agents(children)
        for i, (best, child) in enumerate(zip(self.pop_local.agents, children)):
            self.pop_local.agents[i] = self.update_personal_best(leaders, best, child)
        self.pop = Population(children)
        self.update_archive(children)
