# SPEA2+SDE

**Shifted neighborhood density for many-objective SPEA2.** For each focal point i, a neighbor j contributes only its positive cost differences. The resulting distance matrix is directional. Both the density term and iterative truncation use it. A point dominated by its neighbor sees distance zero to that neighbor. `archive_size` defaults to `pop_size`, which is also the number of evaluations per update. Scale objectives to comparable units.

## Example

Run `python examples/algorithms/exam_spea2_sde.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SPEA2SDE, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 4
    n_queues = 3

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Shift neighbors before estimating density to penalize solutions with poor convergence.
    model = SPEA2SDE(epoch=5, pop_size=24, seed=42)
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

[M. Li, S. Yang, and X. Liu, Shift-based density estimation for Pareto-based algorithms in many-objective optimization, IEEE Transactions on Evolutionary Computation, 2014, 18(3): 348-365](https://bura.brunel.ac.uk/bitstream/2438/12061/1/Fulltext.pdf).

Li, Yang and Liu shift a neighbor’s better coordinates to the focal values for minimization. Both MATLAB distance calculations implement that direction, with self excluded. The Python implementation shares one directed matrix between fitness and truncation and uses the original strength scores. The matrix is accumulated one objective at a time to avoid a population by population by objectives tensor.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/spea2_sde.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_spea2_sde.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_spea2_sde.py) · [Catalogue](index.md)
