# PREA

**Estimate a promising region using directed relative improvements.** PREA chooses a partner for every parent from the indicator matrix or by random sampling. If the first front overflows, it estimates a box and then prunes nearby solutions inside that box.

## Example

Run `python examples/algorithms/exam_prea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import PREA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 2
    n_queues = 6

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # local=0.7 uses the best relative-improvement partner with 70% probability. The remaining
    # matings sample the population.
    model = PREA(epoch=5, pop_size=24, seed=42, local=0.7)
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

[J. Yuan, H.-L. Liu, F. Gu, Q. Zhang and Z. He. Investigating the properties of indicators and an evolutionary many-objective algorithm using promising regions. IEEE Transactions on Evolutionary Computation, 2021, 25(1), 75–86](https://doi.org/10.1109/TEVC.2020.2999100).

The supplied two-pass selection is consistent with a promising region followed by diversity maintenance. To avoid cancellation near a diagonal, Python measures Euclidean distance after removing each vector's mean component. Signed indicator values are recomputed over the survivors after each deletion. Use on unconstrained problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/prea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_prea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_prea.py) · [Catalogue](index.md)
