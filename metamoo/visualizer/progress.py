"""Plots of the final approximation and recorded Pareto fronts."""

import matplotlib.pyplot as plt
import numpy as np

from metamoo.utils.evaluator import igd_metric
from metamoo.visualizer.base_drawer import BaseDrawer


class ParetoFrontPlot(BaseDrawer):
    """Compare a two-objective projection with an optional reference set."""

    def plot(self, data, reference=None, objectives=(1, 2)):
        return self.compare({"Approximation": data}, reference, objectives)

    def compare(self, fronts, reference=None, objectives=(1, 2)):
        columns = self.check_objectives(objectives)
        if len(columns) != 2 or not fronts:
            raise ValueError("Provide at least one front and two objectives")
        datasets = {name: self.check_data(front)[:, columns] for name, front in fronts.items()}
        if reference is not None:
            ref = self.check_data(reference)[:, columns]
        fig, ax = plt.subplots(figsize=self.fig_size, constrained_layout=True)
        if reference is not None:
            ax.scatter(*ref.T, s=13, color="#273850", label="Reference", marker=".")
        colors = plt.cm.viridis(np.linspace(0.18, 0.75, len(datasets)))
        for (name, points), color in zip(datasets.items(), colors):
            ax.scatter(*points.T, s=36, color=color, label=name, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set(
            xlabel=f"Objective {columns[0] + 1}",
            ylabel=f"Objective {columns[1] + 1}",
            title=self.title or "Pareto front",
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
        return self.finish(fig)


class FrontEvolutionPlot(ParetoFrontPlot):
    """Compare a sample of recorded epochs on common axes."""

    def plot(self, history, reference=None, objectives=(1, 2), epochs=None):
        if not len(history):
            raise ValueError("Run with save_history=True")
        if epochs is None:
            epochs = np.unique(np.linspace(1, len(history), 4, dtype=int))
        if any(i < 1 or i > len(history) for i in epochs):
            raise ValueError("Epochs are one-based and must be in the recorded history")
        return self.compare({f"Epoch {i}": history[i - 1] for i in epochs}, reference, objectives)


class ConvergencePlot(BaseDrawer):
    """Inverted generational distance to a fixed reference set across epochs."""

    def plot(self, history, reference):
        if not len(history) or reference is None:
            raise ValueError("Provide a reference front and run with save_history=True")
        ref = self.check_data(reference)
        values = [igd_metric(self.check_data(front), ref) for front in history]
        fig, ax = plt.subplots(figsize=self.fig_size, constrained_layout=True)
        ax.plot(np.arange(1, len(values) + 1), values, color="#087e83", linewidth=2)
        ax.set(xlabel="Epoch", ylabel="Inverted generational distance", title=self.title or "Convergence")
        ax.grid(alpha=0.2)
        return self.finish(fig)
