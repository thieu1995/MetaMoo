#!/usr/bin/env python
# Created by "Thieu" at 21:28, 15/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Use simplex directions to distribute survivors across the objective space.

Run from the repository root after installing MetaMoo with
    python examples/exam_nsga3.py
"""

from metamoo import NSGA3, GaussianFlipMutator, OnePointCrossover, ScatterPlot
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10

    # Five divisions produce 21 simplex directions for the three-objective example.
    model = NSGA3(
        epoch=100,
        pop_size=50,
        crossover=OnePointCrossover(crossover_rate=0.9, seed=SEED),
        mutator=GaussianFlipMutator(kind="single", mutation_rate=0.1, loc=0, scale=1, seed=SEED),
        n_divisions=5,
        seed=SEED,
    )

    # Reuse the same seed when comparing runs on one problem.
    model.solve(problem)

    model.plot_pareto_front(show_plot=True)
    # Objective indices in the plotting API start at 1. ZDT1 has only two objectives.
    if plot3d:
        ScatterPlot(show_plot=True).plot(model.best_front, objectives=(1, 2, 3))


if __name__ == "__main__":
    run_model(get_simple_problem())
    run_model(get_zdt1_problem(), plot3d=False)
