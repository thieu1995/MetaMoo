"""Iterative supervised optimization (Takagi et al.)."""

from metamoo.algorithms.smoa import SMOA


class ISMOA(SMOA):
    """Update the inverse map after each individual infill evaluation."""

    @property
    def batch_size(self):
        return 1
