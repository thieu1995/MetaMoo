# TS-NSGA-II

**Switch from subregion competition to level-based directional sampling.** With M objectives the second stage begins at the fraction 1 − 0.6/M of the evaluation budget. It shortlists Pareto layers by distance from the ideal in normalized coordinates, then assigns a distinct survivor per direction. Mating favors less populated directions after the switch.

## Example

Run `python examples/algorithms/exam_tsnsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import TSNSGA2, FloatVar, Problem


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

    # The first stage favors convergence. The final stage fills reference directions for diversity.
    model = TSNSGA2(epoch=8, pop_size=24, seed=42)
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

[F. Ming, W. Gong, and L. Wang, A two-stage evolutionary algorithm with balanced convergence and diversity for many-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(10): 6222-6234](https://doi.org/10.1109/TSMC.2022.3143657).

The article specifies a convergence phase followed by level-based diversity selection. MATLAB implements the first stage with the same PBI comparison used in RPD-NSGA-II. Its second stage checks the row count of a row vector, so it can accidentally admit every level. We count candidates, keep ties at the cutoff and rescale after each direction as in the snapshot. The level intervals start at the ideal.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/tsnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_tsnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_tsnsga2.py) · [Catalogue](index.md)
