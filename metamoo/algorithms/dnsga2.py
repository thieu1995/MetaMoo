"""Environmental change detection and dynamic NSGA-II (Deb et al.)."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population


def changed(before, after):
    """Compare the same decisions under two environments."""
    return not (
        np.array_equal(before.get_objectives(), after.get_objectives())
        and np.array_equal(before.get_constraints(), after.get_constraints())
    )


class DynamicEnvironment:
    """Set a reproducible epoch clock and keep earlier populations separate."""

    def __init__(self, *args, advance=None, probe=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < probe <= 1 or (advance is not None and not callable(advance)):
            raise ValueError("Use probe in (0,1] and a callable advance")
        self.advance, self.probe = advance, probe

    def pre_initialization_hook(self):
        self.changes = []
        self.snapshots = []
        if self.advance is not None:
            self.advance(self.problem, 0)

    def detect(self, epoch):
        if self.advance is not None:
            self.advance(self.problem, epoch)
        size = len(self.pop.agents)
        ids = self.generator.choice(size, int(np.ceil(size * self.probe)), replace=False)
        before = Population([self.pop.agents[i] for i in ids])
        after = Population(self.make_agents(before.get_solutions()))
        if changed(before, after):
            self.changes.append(epoch)
            self.snapshots.append(self.pop.copy())
            return True
        return False


class DNSGA2(DynamicEnvironment, NSGA2):
    """Respond to changes by refreshing immigrants and reevaluating incumbents."""

    def __init__(self, epoch, pop_size, *, response="mutation", fraction=0.2, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if response not in ("mutation", "random") or not 0 <= fraction <= 1:
            raise ValueError("Invalid change response or fraction")
        self.response, self.fraction = response, fraction

    def respond(self, epoch):
        x = self.pop.get_solutions().astype(float)
        ids = self.generator.choice(len(x), int(self.fraction * len(x)), replace=False)
        if self.response == "mutation":
            mutation = PolynomialMutator(self.problem.lb, self.problem.ub, mutation_rate=1, eta=10)
            mutation.generator = self.generator
            x[ids] = mutation.batch(x[ids])
        else:
            for i in ids:
                x[i] = self.problem.generate_solution()
        self.pop = Population(self.make_agents(x))

    def pre_evolve_hook(self, epoch):
        if self.detect(epoch):
            self.respond(epoch)
            self.fronts_indexes = None
            self._crowding = None
