#!/usr/bin/env python
# Created by "Thieu" at 10:38, 24/10/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Triangulate a front to explore trade-offs among three selected objectives.

Run from the repository root after installing MetaMoo with
    python examples/visualizer/exam_tradeoff.py
"""

import numpy as np

from metamoo import TradeOffPlot


def main():
    pareto_front = np.array(
        [
            [0.1, 0.8, 0.2, 0.4, 0.5],
            [0.2, 0.6, 0.3, 0.5, 0.7],
            [0.3, 0.5, 0.4, 0.3, 0.6],
            [0.4, 0.3, 0.5, 0.2, 0.8],
            [0.5, 0.2, 0.6, 0.1, 0.9],
            [0.6, 0.4, 0.1, 0.8, 0.4],
            [0.7, 0.3, 0.7, 0.6, 0.2],
        ]
    )

    # Set show_plot=False and save_file_path="front.png" to write a single plot.
    plotter = TradeOffPlot(
        fig_size=(10, 6),
        style=None,
        title="Pareto front - Scatter",
        show_plot=True,
        save_file_path=None,
        file_exts=(".png", ".pdf"),
        grid=True,
        view_angle=(30, 30),
        cmap="viridis",
        alpha=0.8,
    )

    # Objective indices start at 1. Labels follow the order of the selected columns.
    plotter.plot(pareto_front, objectives=[1, 4, 5], xyz_labels=None)
    plotter.plot(pareto_front, objectives=[2, 3, 4], xyz_labels=["obj 2", "obj 3", "obj 4"])
    plotter.plot(pareto_front, objectives=[1, 2, 5], xyz_labels="default")


if __name__ == "__main__":
    main()
