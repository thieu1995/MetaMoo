#!/usr/bin/env python
# Created by "Thieu" at 11:02, 24/10/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Evaluate a height function on a grid defined by two objective axes.

Run from the repository root after installing MetaMoo with
    python examples/visualizer/exam_surface.py
"""

import numpy as np

from metamoo import SurfacePlot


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

    def z_func(x, y):
        return np.sin(x) + np.cos(y)

    # Set show_plot=False and save_file_path="front.png" to write a single plot.
    plotter = SurfacePlot(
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
    plotter.plot(pareto_front, z_func=z_func, objectives=[1, 2], xyz_labels=None, n_z_point=200)
    plotter.plot(
        pareto_front,
        z_func=z_func,
        objectives=[2, 3],
        xyz_labels=["obj 2", "obj 3", "z function"],
        n_z_point=500,
    )
    plotter.plot(
        pareto_front,
        z_func=z_func,
        objectives=[3, 5],
        xyz_labels="default",
        show_contour=False,
        show_colorbar=False,
    )


if __name__ == "__main__":
    main()
