"""Real-coded metamodel-assisted search, M2-2 (Deb et al.)."""

from metamoo.algorithms.rgam12 import RGAM12


class RGAM22(RGAM12):
    """Train a single aggregate constraint model alongside the objective models."""

    @staticmethod
    def targets(g):
        return RGAM12.targets(g).sum(1, keepdims=True)
