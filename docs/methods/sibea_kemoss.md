# SIBEA-kEMOSS

**Periodically select a small objective subset for SIBEA.** Every `period` epochs, starting at the first, greedily select `k` objectives by minimizing the worst additive dominance error. `objective_set` holds zero-based indices. Full objective values and final Pareto ranks remain available. Use comparable objective scales since additive error depends on units.

## Example

Run `python examples/algorithms/exam_sibea_kemoss.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, SIBEAkEMOSS


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 3
    n_queues = 4

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Select two objectives every other epoch while retaining all objective values for reporting.
    model = SIBEAkEMOSS(epoch=5, pop_size=24, seed=42, k=2, period=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Prefer a solution that keeps both cost and the worst service deficit small.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Mean reserved capacity", plan.objectives[0])
    print("Deficit for each service", plan.objectives[1:])
    print("Queue allocations", plan.solution.round(2))
```

## Reference and implementation review

[D. Brockhoff and E. Zitzler, Improving hypervolume-based multiobjective evolutionary algorithms by using objective reduction methods, Proceedings of the IEEE Congress on Evolutionary Computation, 2007, 2086-2093](https://doi.org/10.1109/CEC.2007.4424730).

Algorithm 1 of the CEC paper minimizes delta over candidate additions, matching the supplied reduction logic. The snapshot computes hypervolume loss once on a reduced splitting front. MetaMoo applies SIBEA’s iterative loss update in the selected subspace. Reusing a weak dominance mask avoids rebuilding each candidate’s full comparison tensor.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sibea_kemoss.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sibea_kemoss.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sibea_kemoss.py) · [Catalogue](index.md)
