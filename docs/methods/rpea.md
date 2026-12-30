# RPEA

**Shift sparsely populated front points and match survivors to the resulting targets.** `alpha` controls the fraction of the population sampled per objective and `delta` the shift as a fraction of the parental range. Lower signed Tchebycheff distance is preferred.

## Example

Run `python examples/algorithms/exam_rpea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RPEA, FloatVar, Problem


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

    # A delta of 0.1 moves each target toward improvement by 10% of one objective's current range.
    model = RPEA(epoch=5, pop_size=24, seed=42, alpha=0.4, delta=0.1)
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

[Y. Liu, D. Gong, X. Sun, and Y. Zhang, Many-objective evolutionary optimization based on reference points, Applied Soft Computing, 2017, 50: 344-355](https://doi.org/10.1016/j.asoc.2016.11.009).

The supplied implementation uses per-coordinate crowding followed by nondominated target filtering and a signed distance. These steps are retained. The Python version guards zero ranges and restarts target assignment only after each target has been used. Environmental selection assumes an unconstrained problem.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rpea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rpea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rpea.py) · [Catalogue](index.md)
