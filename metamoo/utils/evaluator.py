#!/usr/bin/env python
# Created by "Thieu" at 16:14, 11/03/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from scipy.spatial import cKDTree


def gamma_metric(solutions, pareto_front):
    """Mean distance from each approximation point to the reference set."""
    return float(cKDTree(pareto_front).query(solutions)[0].mean())


def igd_metric(solutions, pareto_front):
    """Inverted generational distance, using the arithmetic mean."""
    return gamma_metric(pareto_front, solutions)


def delta_metric(solutions, pareto_front):
    """Deb's spread for two objectives, including reference endpoints."""
    values = np.asarray(solutions)
    reference = np.asarray(pareto_front)
    if values.shape[1] != 2 or reference.shape[1] != 2:
        raise ValueError("Spread requires two objectives")
    ordered = values[values[:, 0].argsort()]
    if len(ordered) < 2:
        return 1.0
    ends = reference[[reference[:, 0].argmin(), reference[:, 0].argmax()]]
    gaps = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    missing = np.linalg.norm(ordered[[0, -1]] - ends, axis=1).sum()
    total = missing + gaps.sum()
    return (missing + np.abs(gaps - gaps.mean()).sum()) / total if total else 0.0


def generate_true_pareto_front(obj_function, num_points=100):
    """Generate the true Pareto front for a given ZDT function"""
    f1_values = np.linspace(0, 1, num_points)  # Sample f1 values from 0 to 1

    if obj_function.__name__ == "zdt1":
        f2_values = 1 - np.sqrt(f1_values)
    elif obj_function.__name__ == "zdt2":
        f2_values = 1 - (f1_values**2)
    else:
        raise ValueError("Unknown objective function. True Pareto front equation missing.")

    pareto_front = np.column_stack((f1_values, f2_values))
    return pareto_front
