#!/usr/bin/env python
# Created by "Thieu" at 10:49, 24/10/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from typing import List, Union

import matplotlib.pyplot as plt
import numpy as np

from metamoo.core.prototype import Agent
from metamoo.visualizer.base_drawer import BaseDrawer


class SurfacePlot(BaseDrawer):
    def __init__(
        self,
        fig_size=(10, 6),
        style=None,
        title=None,
        show_plot=True,
        save_file_path=None,
        file_exts=(".png", ".pdf"),
        grid=True,
        view_angle=(30, 30),
        cmap="viridis",
        alpha=0.8,
    ):
        super().__init__(fig_size, style, title, show_plot, save_file_path, file_exts)
        self.grid = grid
        self.view_angle = view_angle
        self.cmap = cmap
        self.alpha = alpha

    def check_xyz_labels(self, xyz_labels=None, objectives=None):
        if xyz_labels is None:
            return None
        elif isinstance(xyz_labels, (list, tuple, np.ndarray)):
            return list(xyz_labels)
        else:
            return [f"Objective {idx}" for idx in objectives] + ["z value"]

    @staticmethod
    def _surface_indices(size, rstride=None, cstride=None, rcount=None, ccount=None):
        """Match plot_surface sampling and include both edges of each axis."""
        use_stride = rstride is not None or cstride is not None
        if use_stride and (rcount is not None or ccount is not None):
            raise ValueError("Cannot specify both stride and count arguments")

        def indices(stride, count):
            if use_stride:
                step = 10 if stride is None else stride
            else:
                count = 50 if count is None else count
                if not isinstance(count, (int, np.integer)) or count < 1:
                    raise ValueError("Surface counts must be positive integers")
                step = (size + count - 1) // count
            if not isinstance(step, (int, np.integer)) or step < 1:
                raise ValueError("Surface strides must be positive integers")
            return np.append(np.arange(0, size - 1, step), size - 1)

        return indices(rstride, rcount), indices(cstride, ccount)

    def plot(
        self,
        data: Union[List[Agent], np.ndarray],
        z_func=None,
        objectives=(1, 2),
        xyz_labels=None,
        n_z_point=100,
        show_contour=True,
        show_colorbar=True,
        *,
        rstride=None,
        cstride=None,
        rcount=None,
        ccount=None,
        facecolors=None,
        **kwargs,
    ):
        """Evaluate the full grid for contours and sample the surface by count or stride."""
        # Format the data
        data = self.check_data(data)
        # Format the selected objectives
        objectives = self.check_objectives(objectives, constraint_dim=True)  # [0, 1]
        # Format the xyz_labels
        xyz_labels = self.check_xyz_labels(
            xyz_labels, objectives=list(np.array(objectives) + 1)
        )  # [1, 2] for labels

        # Update the front
        front = data[:, objectives]

        if len(objectives) != 2:
            raise TypeError("Surface plot is only supported for 2D objectives and z functions.")

        # Check number of z points
        if not callable(z_func):
            raise TypeError("z_func must be callable")

        if not isinstance(n_z_point, (int, np.integer)) or n_z_point < 2:
            raise ValueError("n_z_point must be an integer of at least 2")
        rows, cols = self._surface_indices(n_z_point, rstride, cstride, rcount, ccount)
        # Create a grid of points for contour plotting
        x = np.linspace(np.min(front[:, 0]), np.max(front[:, 0]), n_z_point)
        y = np.linspace(np.min(front[:, 1]), np.max(front[:, 1]), n_z_point)
        X, Y = np.meshgrid(x, y)

        # Create a third variable based on some function of the two objectives
        Z = np.asanyarray(z_func(X, Y))
        if Z.shape != X.shape:
            Z = np.broadcast_to(Z, X.shape, subok=True)

        # Sampling before projection keeps every cell quadrilateral. Matplotlib
        # can otherwise project uninitialized padding in shorter edge polygons.
        grid = np.ix_(rows, cols)
        surface_options = kwargs.copy()
        if facecolors is not None:
            surface_options["facecolors"] = np.asarray(facecolors)[np.ix_(rows[:-1], cols[:-1])]
        # Create a 3D plot
        fig = plt.figure(figsize=self.fig_size, clear=True)
        ax = fig.add_subplot(111, projection="3d")

        # Plot the surface
        surf = ax.plot_surface(
            X[grid], Y[grid], Z[grid], rstride=1, cstride=1, cmap=self.cmap, alpha=self.alpha,
            **surface_options,
        )

        # Add contour lines
        if show_contour:
            ax.contour(X, Y, Z, zdir="z", offset=np.min(Z), cmap=self.cmap, linewidths=0.5, **kwargs)

        if self.title:
            ax.set_title(self.title)
        if xyz_labels:
            ax.set_xlabel(xyz_labels[0])
            ax.set_ylabel(xyz_labels[1])
            ax.set_zlabel(xyz_labels[2])
        ax.view_init(elev=self.view_angle[0], azim=self.view_angle[1])

        # Show colorbar
        if show_colorbar:
            plt.colorbar(surf)  # Show color scale

        if self.grid:
            plt.grid(True)
        return self.finish(fig)
