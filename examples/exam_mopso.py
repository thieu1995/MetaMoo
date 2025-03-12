#!/usr/bin/env python
# Created by "Thieu" at 18:02, 17/12/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from metamoo import MOPSO
from metamoo import ScatterPlot
from metamoo.core.benchmark import get_simple_problem, get_complex_problem, get_zdt1_problem


def run_model(problem=None, plot3d=True):
    SEED = 10

    # Initialize the MO-PSO algorithm
    model = MOPSO(epoch=100, pop_size=50, inertia_weight=0.5, c1=1.5, c2=1.5, seed=SEED)

    # Run the evolution process to optimize the objectives
    model.solve(problem)

    ## Plot the resulting Pareto front
    plotter = ScatterPlot(fig_size=(10, 6), style=None, title="Pareto front - Scatter",
                          show_plot=True, save_file_path=None, file_exts=(".png", ".pdf"),
                          grid=True, view_angle=(30, 30), legend_name='Pareto Front')

    # Plot 2D for best pareto front found
    plotter.plot(model.fronts_sorted[0], objectives=[1, 2], xyz_labels=None, c="r", marker="o")

    if plot3d:
        # Plot 3D for best pareto front found
        plotter.plot(model.fronts_sorted[0], objectives=[1, 2, 3], xyz_labels=["obj 1", "obj 2", "obj 3"])


run_model(problem=get_simple_problem(), plot3d=True)
run_model(problem=get_zdt1_problem(), plot3d=False)
run_model(problem=get_complex_problem(), plot3d=False)
