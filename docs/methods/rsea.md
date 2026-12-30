# RSEA

**Balance convergence and diversity on a two-dimensional radial grid.** Each objective acts as an anchor around a circle. Grid tournaments favor sparse cells, then compare distance to the ideal. `pop_size` sets the grid resolution to its square root rounded up.

## Example

Run `python examples/algorithms/exam_rsea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RSEA, FloatVar, Problem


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

    # Try five objectives to see the effect of projecting a higher-dimensional front into a 2D grid.
    # Increasing epoch also delays the shift toward diversity.
    model = RSEA(epoch=5, pop_size=24, seed=42)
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

[C. He, Y. Tian, Y. Jin, X. Zhang, and L. Pan, A radial space division based evolutionary algorithm for many-objective optimization, Applied Soft Computing, 2017, 61: 603-621](https://doi.org/10.1016/j.asoc.2017.08.024).

The radar projection, cell-first tournaments and quadratic convergence schedule follow the supplied approach. New children can improve on the old ideal, so the split uses an updated lower bound. Zero-mass points project to the center. Axis extremes only fill available slots, avoiding population growth when many axes compete for the last slot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rsea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rsea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rsea.py) · [Catalogue](index.md)
