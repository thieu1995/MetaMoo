#!/usr/bin/env python
# Created by "Thieu" at 18:02, 17/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Trace the trade-offs found by a particle swarm with an external archive.

Run from the repository root after installing MetaMoo with
    python examples/exam_mopso.py
"""

from metamoo import MOPSO, ScatterPlot
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10

    # Inertia carries velocity forward. c1 weights personal memory and c2 the archive leader.
    model = MOPSO(epoch=100, pop_size=50, inertia_weight=0.5, c1=1.5, c2=1.5, seed=SEED)

    # Reuse the same seed when comparing runs on one problem.
    model.solve(problem)

    model.plot_pareto_front(show_plot=True)
    # Objective indices in the plotting API start at 1. ZDT1 has only two objectives.
    if plot3d:
        ScatterPlot(show_plot=True).plot(model.best_front, objectives=(1, 2, 3))


if __name__ == "__main__":
    run_model(get_simple_problem())
    run_model(get_zdt1_problem(), plot3d=False)
