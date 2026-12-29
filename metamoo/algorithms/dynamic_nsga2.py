"""Dynamic population growth with current crowding distance (IJCAI 2026)."""

from metamoo.algorithms.current_nsga2 import CurrentNSGA2


class DynamicNSGA2(CurrentNSGA2):
    """Double the survivor budget after each phase of at least tau offspring evaluations."""

    min_population = 4
    initial_size = 4

    def __init__(self, epoch, pop_size, *, tau=100, **kwargs):
        if not isinstance(tau, int) or tau < 1:
            raise ValueError("tau must be a positive integer")
        super().__init__(epoch, pop_size, **kwargs)
        self.tau = tau

    def post_initialization_hook(self):
        self.phase_evaluations = 0

    def survivors(self, pool, fronts):
        size = len(self.pop.agents)
        self.phase_evaluations += size
        if self.phase_evaluations >= self.tau:
            size = min(self.pop_size, 2 * size)
            self.phase_evaluations = 0
        return self.selector.do(pool, fronts, size)
