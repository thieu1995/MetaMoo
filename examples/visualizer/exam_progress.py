"""Trace changes to a design front during one NSGA-II search.

Run from the repository root after installing MetaMoo with
    python examples/visualizer/exam_progress.py
"""

import numpy as np

from metamoo import NSGA2, FloatVar, FrontEvolutionPlot, Problem


def main():
    # Decide how much to reserve in each of six service queues. Capacity costs money
    # while a shortfall hurts service. Both objectives should decrease.
    demand = np.array([0.3, 0.7, 0.9, 0.4, 0.6, 0.8])

    def objectives(x):
        return x.mean(), np.mean(np.maximum(demand - x, 0) ** 2)

    task = Problem(FloatVar([0] * 6, [1] * 6), objectives=objectives)
    # With save_history enabled, each epoch records its current objective vectors.
    model = NSGA2(epoch=40, pop_size=50, seed=42, save_history=True)
    model.solve(task)
    # Choose epochs explicitly to inspect how the front fills in during the run.
    FrontEvolutionPlot(show_plot=True, title="Capacity and service shortfall").plot(
        model.history, epochs=[1, 5, 15, 40]
    )


if __name__ == "__main__":
    main()
