# LMPFE

**Fit separate power surfaces to different parts of the evolving Pareto front.** `regions` caps the number of local models. `frequency` is the fraction of the run between fits, with zero requesting a fit each epoch. `theta` balances approximation and projected spacing.

## Example

Run `python examples/algorithms/exam_lmpfe.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LMPFE, FloatVar, Problem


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

    # Three local models allow different parts of the front to curve differently. Set regions=1 for
    # a single global fit.
    model = LMPFE(epoch=5, pop_size=24, seed=42, regions=3, frequency=0.2)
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

[Y. Tian, L. Si, X. Zhang, K. C. Tan, and Y. Jin, Local model based Pareto front estimation for multi-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2023, 53(1): 623-634](https://doi.org/10.1109/TSMC.2022.3186546).

The supplied allocation routine starts with no assigned rows and tests only previously assigned rows, effectively using the nearest center alone. Here a point first considers covering regions, falling back to the nearest center. Local exponents use bounded least squares. Ray intersections use bisection and the spacing calculation tolerates one neighbor. Unsplit coincident groups need fewer models.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lmpfe.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lmpfe.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lmpfe.py) · [Catalogue](index.md)
