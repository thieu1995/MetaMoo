# AGE-MOEA-II

**Estimate curvature by Newton iteration and approximate geodesic distances.** The closest non-extreme point to the normalized ideal determines the fitted exponent. The solver projects endpoints and their midpoint onto the fitted front. This differs from the diagonal estimate in `AGEMOEA`.

## Example

Run `python examples/algorithms/exam_age2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import AGEMOEA2, FloatVar, Problem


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

    # The solver fits the curvature of the first front and measures distances along that surface.
    model = AGEMOEA2(epoch=5, pop_size=24, seed=42)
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

[A. Panichella, An improved Pareto front modeling algorithm for large- scale many-objective optimization, Proceedings of the Genetic and Evolutionary Computation Conference, 2022](https://doi.org/10.1145/3512290.3528732).

The existing MetaMoo class and the [author’s artifact](https://zenodo.org/records/6462859) use Newton–Raphson and geodesic distance. The MATLAB helper projects a chord midpoint to approximate the arc. We retain that approximation, rescale rows before exponentiation to prevent underflow and guard singular fits. All fronts share normalized units. MATLAB uses raw distances on later fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/age2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_age2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_age2.py) · [Catalogue](index.md)
