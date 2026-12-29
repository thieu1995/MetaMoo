"""Truthful crowding distance, arXiv:2407.17687."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.selector import Nsga2Selector


def truthful_crowding(costs):
    """Prefer points far from all predecessors in each minimization order."""
    values = np.asarray(costs, dtype=float)
    span = np.ptp(values, axis=0)
    normalized = (values - values.min(axis=0)) / np.where(span, span, 1)
    distances = cdist(normalized, normalized, metric="cityblock")
    scores = np.zeros(len(values))
    upper = np.triu_indices(len(values))
    for column in values.T:
        order = column.argsort(kind="stable")
        earlier = distances[np.ix_(order, order)]
        earlier[upper] = np.inf
        scores[order] += earlier.min(axis=1)
    return scores


class TruthfulSelector(Nsga2Selector):
    def truncate(self, front, size):
        scores = truthful_crowding([agent.costs for agent in front])
        return np.argsort(-scores, kind="stable")[:size]


class TruthfulNSGA2(NSGA2):
    """NSGA-II using truthful crowding on the splitting front."""

    selector_type = TruthfulSelector
