#!/usr/bin/env python
# Created by "Thieu" at 4:28 PM, 16/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from metamoo import NSGA1, ArithmeticCrossover, ScatterPlot, SwapMutator
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10
    # Initialize the NSGA algorithm
    model = NSGA1(
        epoch=100,
        pop_size=50,
        crossover=ArithmeticCrossover(crossover_rate=0.8, seed=SEED),
        mutator=SwapMutator(mutation_rate=0.1, seed=SEED),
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
