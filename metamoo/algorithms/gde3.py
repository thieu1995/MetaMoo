"""Generalized differential evolution 3, Kukkonen and Lampinen (2005)."""

from metamoo.algorithms.nsde import NSDE


class GDE3(NSDE):
    """Pareto competition before rank and crowding truncation."""

    def __init__(self, epoch, pop_size, scale=0.5, cr=0.5, **kwargs):
        super().__init__(epoch, pop_size, scale, cr, **kwargs)

    def compete(self, parent, child):
        if self.dominates(parent, child):
            return [parent]
        if self.dominates(child, parent):
            return [child]
        return [parent, child]
