# A-NSGA-III

**Adaptive simplex directions for crowded NSGA-III niches.** After survival, a direction with at least two associated solutions receives a centered simplex of trial directions. Directions outside the first orthant and duplicates are discarded. Original directions persist. Only occupied additions survive. Pass `n_divisions` for a regular lattice or `ref_dirs` and an optional positive `interval` for a custom set. The default step is the smallest pairwise Euclidean distance divided by √2. Adaptation uses no extra evaluations. Inspect `model.ref_points` after solving.

## Example

Run `python examples/algorithms/exam_ansga3.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ANSGA3, FloatVar, Problem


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

    # Start with three divisions of the simplex. The solver adds directions near crowded niches.
    model = ANSGA3(epoch=5, pop_size=24, seed=42, n_divisions=3)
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

[H. Jain and K. Deb, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part II: Handling constraints and extending to an adaptive approach, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 602-622](https://doi.org/10.1109/TEVC.2013.2281534).

The MATLAB routine matches the crowded-niche trigger and centered offset in [Jain and Deb's description, Algorithm 2](https://www.egr.msu.edu/~kdeb/papers/c2013014.pdf). It reassociates unnormalized objectives and assumes the initial direction count is the population size. MetaMoo uses the normalized NSGA-III coordinates for both stages, keeps the actual supplied directions, and expands each crowded center once per adaptation. This avoids sensitivity to objective units and repeated work when the population contains copies.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ansga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ansga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ansga3.py) · [Catalogue](index.md)
