#!/usr/bin/env python
# Created by "Thieu" at 10:24 AM, 10/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from bisect import bisect_right
from typing import List

import numpy as np

from metamoo.core.prototype import Agent


def dominates(agent1: Agent, agent2: Agent):
    """
    Check if the objectives of obj1 dominate the objectives of obj2 using NumPy.

    obj1 and obj2 are arrays (or lists) of objective values.
    """
    obj1 = np.array(agent1.costs)
    obj2 = np.array(agent2.costs)
    # Check if obj1 is better or equal in all objectives
    better_or_equal = np.all(obj1 <= obj2)
    # Check if obj1 is strictly better in at least one objective
    strictly_better = np.any(obj1 < obj2)
    return better_or_equal and strictly_better


def classify_agents(agents: List[Agent]):
    """Classify solutions into non-dominated and dominated sets"""
    first = front_indices([a.costs for a in agents], limit=1)
    keep = set(first[0]) if first else set()
    groups = ([], [])
    for i, agent in enumerate(agents):
        groups[int(i not in keep)].append(agent.solution)
    return groups


def dominance_matrix(values):
    """Entry (i, j) indicates strict Pareto dominance of j by i."""
    values = np.asarray(values)
    better = np.zeros((len(values), len(values)), dtype=bool)
    for column in values.T:
        better |= column[:, None] < column
    return better & ~better.T


def _two_objective_fronts(values):
    """Sweep by x then y. Each rank stores its smallest y so far."""
    tails, ranks = [], [0] * len(values)
    previous = None
    order = np.lexsort((values[:, 1], values[:, 0]))
    for i, point in zip(order.tolist(), values[order].tolist()):
        if point != previous:
            rank = bisect_right(tails, point[1])
            if rank == len(tails):
                tails.append(point[1])
            else:
                tails[rank] = point[1]
            previous = point
        ranks[i] = rank
    fronts = [[] for _ in tails]
    for i, rank in enumerate(ranks):
        fronts[rank].append(i)
    return fronts


def front_indices(values, limit=None):
    """Return complete fronts up to the requested survivor count, in input order."""
    values = np.asarray(values)
    if not len(values) or (limit is not None and limit <= 0):
        return []
    if values.shape[1] == 2:
        fronts = _two_objective_fronts(values)
        if limit is None:
            return fronts
        for i, front in enumerate(fronts):
            limit -= len(front)
            if limit <= 0:
                return fronts[: i + 1]
        return fronts
    dominance = dominance_matrix(values)
    counts = dominance.sum(axis=0)
    fronts = []
    target = len(values) if limit is None else min(limit, len(values))
    while target > 0:
        current = np.flatnonzero(counts == 0)
        fronts.append(current.tolist())
        target -= len(current)
        if target > 0:
            counts[current] = -1
            counts -= dominance[current].sum(axis=0)
    return fronts


def non_dominated_sorting(agents: List[Agent]):
    """Return population indices and agents grouped by Pareto rank."""
    fronts = front_indices([a.costs for a in agents])
    return fronts, [[agents[i] for i in front] for front in fronts]
