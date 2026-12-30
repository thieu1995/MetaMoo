# GFM-MOEA

**Guide selection by a fitted power surface.** Every `frequency` fraction of the run, fit one exponent and one scale per objective to the previous first front. `theta` weights signed distance to that surface against spacing between projected neighbours.

## Example

Run `python examples/algorithms/exam_gfmmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import GFMMOEA, FloatVar, Problem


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

    # Set frequency to zero to refit every generation. Increase theta to favour convergence over
    # spacing.
    model = GFMMOEA(epoch=5, pop_size=24, seed=42, theta=0.2, frequency=0.25)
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

[Y. Tian, X. Zhang, R. Cheng, C. He, and Y. Jin, Guiding evolutionary multi-objective optimization with generic front modeling, IEEE Transactions on Cybernetics, 2020, 50(3): 1106-1119](https://doi.org/10.1109/TCYB.2018.2883914).

The generic model and the two selection terms match Tian et al. The supplied radial gradient iteration accepts updates using a population-wide error. Here each nonzero ray is intersected independently by bisection. Bounded least squares keeps parameters positive, the ideal maps to itself and protection of extremes relaxes if they alone exceed the capacity.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/gfmmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_gfmmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_gfmmoea.py) · [Catalogue](index.md)
