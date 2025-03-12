#!/usr/bin/env python
# Created by "Thieu" at 16:19, 11/03/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from metamoo import Optimizer, Population, Agent
from metamoo.core.interactive_selector import select_leaders_by_human_interaction
from metamoo.utils.evaluator import gamma_metric, delta_metric
from metamoo.visualizer.pf import plot_pareto_front


class IMOPSO(Optimizer):
    """
    Interactive Multi-Objective Particle Swarm Optimization (IMOPSO) algorithm.
    """
    def __init__(self, epoch, pop_size, inertia_weight=0.5, c1=1.5, c2=1.5,
                 seed=None, repairer=None, *args, **kwargs):
        super().__init__(seed, repairer, *args, **kwargs)
        self.epoch = epoch
        self.pop_size = pop_size
        self.inertia_weight = inertia_weight    # Fixed inertia
        self.c1 = c1
        self.c2 = c2    # Cognitive and social coefficients

    def post_initialization_hook(self):
        # Initialize velocities randomly
        self.vec_bound = (self.problem.ub - self.problem.lb) * 0.1
        self.velocities = self.generate_uniform_matrix(-self.vec_bound, self.vec_bound, size=(self.pop_size, self.problem.n_dims))

        # Initialize personal bests (pBest) and archive (initialized as the non-dominated solutions)
        self.pop_local = self.pop.copy()
        fronts_idx, fronts_new = self.non_dominated_sorting(self.pop.agents)
        self.archive = fronts_new[0]
        self.true_pareto_front = self.problem.get_true_pareto_front()

    def apply_craziness(self, vec):
        """
        Apply craziness factor (Equation 10 & 11)
        Nếu vận tốc quá thấp, thêm nhiễu Gaussian để tránh hội tụ sớm
        """
        chi = np.zeros(self.problem.n_dims)  # Nhiễu Delta χ
        velocity_threshold = 0.03 * (self.problem.ub - self.problem.lb)  # Equation 10 threshold
        for idx in range(self.problem.n_dims):
            if np.abs(vec[idx]) < velocity_threshold[idx]:
                sigma_n = 0.08 - (np.abs(vec[idx]) / (self.problem.ub[idx] - self.problem.lb[idx]))  # Equation 11
                chi[idx] = self.generator.normal(0, sigma_n)  # Thêm nhiễu Gaussian
            else:
                chi[idx] = 0  # Không có nhiễu nếu vận tốc đủ lớn
        return chi

    def update_pbest(self, gbest_selected, pbest):
        """
        Update pbest using Equation (8)
        Chọn giải pháp trong gbest_selected gần nhất với pbest hiện tại.
        """
        if len(gbest_selected) >= 1:
            gbest_pos = np.array([agent.solution for agent in gbest_selected])
            distances = np.linalg.norm(gbest_pos - pbest.solution, axis=1)  # Tính khoảng cách từ pbest đến từng gbest
            closest_index = np.argmin(distances)  # Chọn chỉ mục của gbest gần nhất
            return gbest_selected[closest_index]  # Cập nhật pbest
        else:
            return pbest

    def finalize(self):
        # Evaluate final performance
        tpf = self.problem.get_true_pareto_front()
        fit_matrix = np.array([agent.objectives for agent in self.pop.agents])
        fit_archive = np.array([agent.objectives for agent in self.archive])
        gamma = gamma_metric(fit_matrix, tpf)
        delta = delta_metric(fit_matrix, tpf)
        print(f"Final Performance Metrics:\nϒ (Gamma) = {gamma:.4f}\nΔ (Delta) = {delta:.4f}")
        # Plot Pareto front
        plot_pareto_front(fit_matrix, archive_pf=fit_archive, true_pf=tpf)

    def evolve(self, epoch):
        # Select leaders from the archive
        leaders = select_leaders_by_human_interaction(self.archive)
        if len(leaders) <= 1:
            leader = leaders[0]
        else:
            leader = leaders[self.generator.choice(len(leaders))]

        pop_new = []
        for idx in range(0, self.pop_size):
            # Update velocity
            r1, r2 = self.generator.random(self.problem.n_dims), self.generator.random(self.problem.n_dims)
            vec = (self.inertia_weight * self.velocities[idx] +
                             self.c1 * r1 * (self.pop_local.agents[idx].solution - self.pop.agents[idx].solution) +
                             self.c2 * r2 * (leader.solution - self.pop.agents[idx].solution))
            chi = self.apply_craziness(vec)
            # Clamp velocities
            self.velocities[idx] = np.clip(vec, -self.vec_bound, self.vec_bound)
            # Update position
            pos_new = self.pop.agents[idx].solution + self.velocities[idx] + chi
            agent = Agent(solution=pos_new)
            agent = self.repair_agent(agent)
            agent = self.evaluate_agent(agent)
            pop_new.append(agent)

            # Update personal best
            self.pop_local.agents[idx] = self.update_pbest(leaders, self.pop_local.agents[idx])

        # Perform non-dominated sorting
        _, fronts_new = self.non_dominated_sorting(pop_new + self.pop.agents + self.archive)
        self.archive = fronts_new[0]

        # Update the population
        self.pop = Population(pop_new)
