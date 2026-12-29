#!/usr/bin/env python
# Created by "Thieu" at 3:13 PM, 22/10/2024 --------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from pathlib import Path
from typing import List, Union

import matplotlib.pyplot as plt
import numpy as np

from metamoo.core.prototype import Agent


class BaseDrawer:
    def __init__(
        self,
        fig_size=(10, 6),
        style=None,
        title=None,
        show_plot=False,
        save_file_path=None,
        file_exts=(".png", ".pdf"),
        **kwargs,
    ):
        self.fig_size = fig_size
        self.style = style
        self.title = title
        self.show_plot = show_plot
        self.save_file_path = save_file_path
        self.file_exts = file_exts
        self.kwargs = kwargs

        if self.style:
            plt.style.use(self.style)

    @staticmethod
    def print_available_styles():
        print(plt.style.available)

    def check_data(self, data):
        if hasattr(data, "get_objectives"):
            data = data.get_objectives()
        if len(data) and isinstance(data[0], Agent):
            data = [a.objectives for a in data]
        values = np.asarray(data, dtype=float)
        if values.ndim != 2 or not values.size or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty finite objective matrix")
        return values

    def check_objectives(self, objectives=None, constraint_dim=True):
        if objectives is None:
            return [0, 1] if constraint_dim else None
        indices = np.asarray(objectives)
        if (
            indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind not in "iu"
            or np.any(indices < 1)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Use distinct one-based objective indices")
        if constraint_dim and len(indices) not in (2, 3):
            raise ValueError("Select two or three objectives")
        return (indices - 1).tolist()

    def finish(self, fig):
        """Save each requested format once and return a reusable, detached figure."""
        try:
            if self.save_file_path:
                path = Path(self.save_file_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix.lower().lstrip(".") in fig.canvas.get_supported_filetypes():
                    fig.savefig(path, bbox_inches="tight")
                else:
                    for ext in self.file_exts:
                        fig.savefig(f"{path}.{ext.lstrip('.')}", bbox_inches="tight")
            if self.show_plot and plt.get_backend().lower() != "agg":
                plt.show()
            return fig
        finally:
            plt.close(fig)

    def check_xyz_labels(self, xyz_labels=None, objectives=None):
        if xyz_labels is None:
            return None
        elif isinstance(xyz_labels, (list, tuple, np.ndarray)):
            return list(xyz_labels)
        else:
            return [f"Objective {idx}" for idx in objectives]

    def plot(self, data: Union[List[Agent], np.ndarray], objectives=(1, 2), **kwargs):
        raise NotImplementedError("Subclass must implement abstract method")
