#!/usr/bin/env python
# Created by "Thieu" at 16:16, 11/03/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import matplotlib.pyplot as plt


def plot_pareto_front(solutions, archive_pf, true_pf=None, title="Pareto Front Approximation"):
    """ Visualize the Final population, archive Pareto front, and true Pareto front"""
    solutions = np.array(solutions)
    archive_pf = np.array(archive_pf)
    if true_pf is not None:
        true_pf = np.array(true_pf)

    plt.figure(figsize=(8, 6))
    if true_pf is not None:
        plt.scatter(true_pf[:, 0], true_pf[:, 1], label="True Pareto Front", color="red")
    plt.scatter(solutions[:, 0], solutions[:, 1], label="Solutions", color="blue", alpha=0.6)
    plt.scatter(archive_pf[:, 0], archive_pf[:, 1], label="Archive PF Found", color="green", alpha=0.6)
    plt.xlabel("Objective 1")
    plt.ylabel("Objective 2")
    plt.legend()
    plt.title(title)
    plt.show()
