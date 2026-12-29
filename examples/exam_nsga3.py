#!/usr/bin/env python
# Created by "Thieu" at 21:28, 15/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from metamoo import NSGA3, GaussianFlipMutator, OnePointCrossover, ScatterPlot
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10

    # Initialize the NSGA-III algorithm
    model = NSGA3(
        epoch=100,
        pop_size=50,
        crossover=OnePointCrossover(crossover_rate=0.9, seed=SEED),
        mutator=GaussianFlipMutator(kind="single", mutation_rate=0.1, loc=0, scale=1, seed=SEED),
        n_divisions=5,
        seed=SEED,
    )

    # Run the evolution process to optimize the objectives
    model.solve(problem)

    model.plot_pareto_front(show_plot=True)
    if plot3d:
        ScatterPlot(show_plot=True).plot(model.best_front, objectives=(1, 2, 3))


if __name__ == "__main__":
    run_model(get_simple_problem())
    run_model(get_zdt1_problem(), plot3d=False)
