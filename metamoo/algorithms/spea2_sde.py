"""Shift-based density estimation in SPEA2 (Li, Yang and Liu, 2014)."""

from metamoo.algorithms.spea2 import SPEA2
from metamoo.utils.distance import shifted_distances


class SPEA2SDE(SPEA2):
    """Use directed distances for both k-neighbor density and archive deletion."""

    distances = staticmethod(shifted_distances)
