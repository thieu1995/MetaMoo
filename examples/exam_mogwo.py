#!/usr/bin/env python
# Created by "Thieu" at 19:27, 17/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Explore a front using grey wolf search with leaders drawn from the archive.

Run from the repository root after installing MetaMoo with
    python examples/exam_mogwo.py
"""

from metamoo import MOGWO, ScatterPlot
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10

    # Each update uses leaders sampled from the current archive of trade-offs.
    model = MOGWO(epoch=100, pop_size=50, seed=SEED)

    # Reuse the same seed when comparing runs on one problem.
    model.solve(problem)

    model.plot_pareto_front(show_plot=True)
    # Objective indices in the plotting API start at 1. ZDT1 has only two objectives.
    if plot3d:
        ScatterPlot(show_plot=True).plot(model.best_front, objectives=(1, 2, 3))


if __name__ == "__main__":
    run_model(get_simple_problem())
    run_model(get_zdt1_problem(), plot3d=False)
