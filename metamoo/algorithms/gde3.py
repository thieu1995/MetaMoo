"""Generalized differential evolution 3, Kukkonen and Lampinen (2005)."""

import numpy as np

from metamoo.algorithms.nsde import NSDE
from metamoo.core.prototype import Population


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

    def competition(self, children):
        if type(self).compete is not GDE3.compete:
            return super().competition(children)
        parents, trials = self.pop.get_costs(), Population(children).get_costs()
        better = np.any(parents < trials, axis=1)
        worse = np.any(parents > trials, axis=1)
        mask = np.column_stack((better | ~worse, worse | ~better)).ravel()
        pool = [a for pair in zip(self.pop.agents, children) for a in pair]
        return [pool[i] for i in np.flatnonzero(mask)]
