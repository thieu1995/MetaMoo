#!/usr/bin/env python
# Created by "Thieu" at 18:36, 17/12/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from metamoo import Optimizer, Population, Agent


class MOGWO(Optimizer):
    def __init__(self, epoch, pop_size, seed=None, repairer=None, *args, **kwargs):
        super().__init__(seed, repairer, *args, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size

    def post_initialization_hook(self):
        # Initialize velocities randomly
        self.a_max = 2  # Maximum value for 'a' (which is reduced linearly over time)

        # Initialize personal bests (pBest) and archive (initialized as the non-dominated solutions)
        self.fronts_indexes, self.fronts_sorted = self.non_dominated_sorting(self.pop.agents)
        self.archive = self.fronts_sorted[0]

    # --- Grey Wolf Optimization Update ---
    def updater(self, wolf_pos, alpha_pos, beta_pos, delta_pos, a):
        """Update the position of a grey wolf."""
        r1, r2 = self.generator.random(self.problem.n_dims), self.generator.random(self.problem.n_dims)
        A = 2 * a * r1 - a  # A parameter to simulate the hunting behavior
        C = 2 * r2  # C parameter
        D_alpha = np.abs(C * alpha_pos - wolf_pos)
        D_beta = np.abs(C * beta_pos - wolf_pos)
        D_delta = np.abs(C * delta_pos - wolf_pos)

        # Update the position
        new_position = wolf_pos + A * (D_alpha + D_beta + D_delta)
        return new_position

    def evolve(self, epoch):
        # Sorting solutions based on Crowding distance
        archive = self.archive
        if len(self.archive) < 3:
            archive = self.fronts_sorted[0] + self.fronts_sorted[1]
        pop_sorted = self.sort_pop_by_crowding_distance(archive)
        # Update alpha, beta, delta (leaders)
        alpha_position = pop_sorted[0].solution  # Alpha (best)
        beta_position = pop_sorted[1].solution   # Beta (second best)
        delta_position = pop_sorted[2].solution   # Delta (third best)

        # Update each wolf's position
        a = self.a_max - epoch * (self.a_max / self.epoch)  # 'a' decreases over time
        pop_new = []
        for idx in range(0, self.pop_size):
            # Update position
            pos_new = self.updater(self.pop.agents[idx].solution, alpha_position, beta_position, delta_position, a)
            agent = Agent(solution=pos_new)
            agent = self.repair_agent(agent)
            agent = self.evaluate_agent(agent)
            pop_new.append(agent)

        # Perform non-dominated sorting
        _, fronts_sorted = self.non_dominated_sorting(pop_new + self.pop.agents + self.archive)
        self.archive = fronts_sorted[0]

        # Update the population
        self.pop = Population(pop_new)
