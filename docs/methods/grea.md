# GrEA

**Use grid dominance, neighborhood crowding and cell position for selection.** `divisions` specifies the number of intervals per objective. The default follows the dimension-dependent grid in the source. Tournaments check Pareto and grid dominance, then neighborhood crowding. In the splitting front each choice increases nearby ranks to discourage repeated selection.

## Example

Run `python examples/algorithms/exam_grea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, GrEA, Problem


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

    # Split each objective axis into eight intervals to estimate density without a full grid array.
    model = GrEA(epoch=5, pop_size=24, seed=42, divisions=8)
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

[S. Yang, M. Li, X. Liu, and J. Zheng, A grid-based evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2013, 17(5): 721-736](https://doi.org/10.1109/TEVC.2012.2227145).

The paper’s three-level ordering and penalties M+2 for the same cell, M for grid dominance and up to M−1 for neighbors agree with the MATLAB routines. We propagate the largest neighbor penalty to grid-dominated points and give constant objective columns zero cell offset. The original population order is independent of tournament outcome categories.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/grea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_grea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_grea.py) · [Catalogue](index.md)
