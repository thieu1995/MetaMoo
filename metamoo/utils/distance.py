import numpy as np

from metamoo.core.prototype import Agent


def calculate_crowding_distance(list_agents):
    """Compute NSGA-II crowding distances within one front."""
    if len(list_agents) == 0:
        return np.empty(0)
    if isinstance(list_agents[0], Agent):
        list_agents = [a.costs for a in list_agents]
    values = np.asarray(list_agents, dtype=float)
    if values.ndim != 2:
        raise ValueError("Expected a matrix of objectives")
    if len(values) <= 2:
        return np.full(len(values), np.inf)
    dist = np.zeros(len(values))
    for column in values.T:
        order = column.argsort(kind="stable")
        span = column[order[-1]] - column[order[0]]
        if span > 0:
            dist[order[[0, -1]]] = np.inf
            dist[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / span
    return dist


def shifted_distances(values):
    """Directed distances from row i to the worse coordinates of row j."""
    values = np.asarray(values, dtype=float)
    squared = np.zeros((len(values), len(values)))
    for column in values.T:
        gap = np.maximum(column[None, :] - column[:, None], 0)
        squared += gap * gap
    return np.sqrt(squared)
