# RPD-NSGA-II

**Refine nondominated layers by PBI competition within reference directions.** Provide one `ref_dirs` row per particle, or use an automatically generated simplex. `penalty` scales the perpendicular part of the boundary intersection score. Short perpendicular distances break final-front and mating ties.

## Example

Run `python examples/algorithms/exam_rpdnsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RPDNSGA2, FloatVar, Problem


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

    # A penalty of five favors solutions close to their own reference direction.
    model = RPDNSGA2(epoch=5, pop_size=24, seed=42, penalty=5)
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

[M. Elarbi, S. Bechikh, A. Gupta, L. B. Said, and Y. S. Ong, A new decomposition-based NSGA-II for many-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2018, 48(7): 1191-1210](https://doi.org/10.1109/TSMC.2017.2654301).

The original reference-point dominance relation orders nondominated candidates sharing a direction. The MATLAB scan interleaves Pareto and regional comparisons and can ignore candidates already marked earlier in the pass. We first find the currently nondominated set and then take all tied best PBI scores per direction. As in MATLAB, maximal first-front coordinates are protected by zeroing their distances.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rpdnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rpdnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rpdnsga2.py) · [Catalogue](index.md)
