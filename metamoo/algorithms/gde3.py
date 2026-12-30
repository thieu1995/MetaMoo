"""Generalized differential evolution 3, Kukkonen and Lampinen (2005)."""

import numpy as np

from metamoo.algorithms.current_nsga2 import CurrentSelector
from metamoo.algorithms.nsde import NSDE
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices


class GDE3(NSDE):
    """Feasibility and weak dominance before iterative pruning."""

    selector_type = CurrentSelector

    def __init__(self, epoch, pop_size, scale=0.5, cr=0.5, **kwargs):
        super().__init__(epoch, pop_size, scale, cr, **kwargs)

    def compete(self, parent, child):
        if child.cv:
            if not parent.cv:
                return [parent]
            accept = np.all(np.maximum(child.violations, 0) <= np.maximum(parent.violations, 0))
            return [child if accept else parent]
        if parent.cv or np.all(np.asarray(child.costs) <= parent.costs):
            return [child]
        return [parent] if self.dominates(parent, child) else [parent, child]

    def competition(self, children):
        if type(self).compete is not GDE3.compete or any(
            a.violations is not None for a in self.pop.agents + children
        ):
            return super().competition(children)
        parents, trials = self.pop.get_costs(), Population(children).get_costs()
        better = np.any(parents < trials, axis=1)
        worse = np.any(parents > trials, axis=1)
        mask = np.column_stack((better, worse | ~better)).ravel()
        pool = [a for pair in zip(self.pop.agents, children) for a in pair]
        return [pool[i] for i in np.flatnonzero(mask)]

    @staticmethod
    def non_dominated_sorting(agents):
        """Infeasible fronts use violation vectors instead of total violation."""
        fronts = []
        if agents:
            cv = Population(agents).get_cv()
            for mask in (cv == 0, cv > 0):
                ids = np.flatnonzero(mask)
                if len(ids):
                    subset = Population([agents[i] for i in ids])
                    values = (
                        subset.get_costs() if cv[ids[0]] == 0 else np.maximum(subset.get_constraints(), 0)
                    )
                    fronts.extend(ids[f].tolist() for f in front_indices(values))
        return fronts, [[agents[i] for i in f] for f in fronts]

    def reduce(self, pool):
        if len(pool) == self.pop_size:
            return pool
        return self.survivors(pool, self.non_dominated_sorting(pool)[0])
