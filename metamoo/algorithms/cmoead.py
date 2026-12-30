"""Constraint MOEA/D as described by Jain and Deb (2014), Section IV."""

import numpy as np

from metamoo.algorithms.moead import LimitedMOEAD


class CMOEAD(LimitedMOEAD):
    """Compare violations before invoking the scalar objective."""

    def __init__(self, *args, aggregation="pbi", **kwargs):
        super().__init__(*args, aggregation=aggregation, **kwargs)

    def replacements(self, child, indices):
        violation = np.array([self.pop.agents[j].cv for j in indices])
        keep = violation > child.cv
        if child.cv == 0:
            feasible = violation == 0
            ids = indices[feasible]
            if len(ids):
                keep[feasible] = self.scalarize(child.costs, ids) < self.scalarize(self.costs[ids], ids)
        return indices[keep][: self.max_replacements]
