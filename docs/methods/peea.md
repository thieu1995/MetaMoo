# PeEA

**Estimate front curvature and reward solutions separated by dimensional margin.** PeEA switches between sum and maximum scalarization. It protects axis extremes and prunes the weaker member of a crowded angular pair. Use it on unconstrained many-objective problems.

## Example

Run `python examples/algorithms/exam_peea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, PeEA, Problem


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

    # There are four objectives including capacity. Leave room for interior points by choosing
    # a population larger than this count.
    model = PeEA(epoch=5, pop_size=24, seed=42)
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

[L. Li, G. G. Yen, A. Sahoo, L. Chang, and T. Gu, On the estimation of pareto front and dimensional similarity in many-objective evolutionary algorithm, Information Sciences, 2021, 563: 375-400](https://doi.org/10.1016/j.ins.2021.03.008).

The MATLAB key-point loop repeats one scalarization and indexes the resulting matrix as a vector. MetaMoo evaluates the entire normalized cost vector at the diagonal key point. Its Euclidean length times the square root of M determines the switch. The margin measure and square-root neighbor index follow the supplied code. Collapsed axes use safe scales.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/peea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_peea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_peea.py) · [Catalogue](index.md)
