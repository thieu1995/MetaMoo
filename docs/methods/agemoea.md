# AGE-MOEA

**Estimate the front exponent from the point nearest the diagonal.** AGE-MOEA protects axis extremes and ranks other first-front solutions by their two nearest Lp distances to previously selected points divided by their radius. Subsequent fronts use inverse radius. The separate `AGEMOEA2` solver changes both the exponent estimator and distance.

## Example

Run `python examples/algorithms/exam_agemoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import AGEMOEA, FloatVar, Problem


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

    # The solution closest to the diagonal sets the Lp exponent for the diversity calculation.
    model = AGEMOEA(epoch=5, pop_size=24, seed=42)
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

[A. Panichella, An adaptive evolutionary algorithm based on non-euclidean geometry for many-objective optimization, Proceedings of the Genetic and Evolutionary Computation Conference, 2019, 595-603](https://doi.org/10.1145/3321707.3321839).

The paper and MATLAB both use the diagonal projection of a central point. MATLAB divides lower fronts by intercepts before subtracting an unscaled ideal. We translate first and apply the same scale to every front. The shared geometry helper uses distinct axis extremes, full precision, a linear fallback and an exponent cap of 20 for numerical stability.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/agemoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_agemoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_agemoea.py) · [Catalogue](index.md)
