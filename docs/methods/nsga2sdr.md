# NSGA-II-SDR

**Strengthen dominance by comparing convergence within adaptive angular niches.** The nearest angular separations define the niche width. Within a niche lower summed normalized cost wins. Across niches a solution must improve by a factor that grows with angle. The previous best layer sets the upper scale.

## Example

Run `python examples/algorithms/exam_nsga2sdr.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import NSGA2SDR, FloatVar, Problem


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

    # Two nearby directions compete more strongly than two widely separated directions.
    model = NSGA2SDR(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, R. Cheng, X. Zhang, Y. Su, and Y. Jin, A strengthened dominance relation considering convergence and diversity for evolutionary many- objective optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(2): 331-345](https://doi.org/10.1109/TEVC.2018.2866854).

The paper introduces adaptive angular niches. We follow the MATLAB sum-distance criterion and conditional range scaling. The angle order statistic is taken over unique nearest angles as in the source, excluding self-pairs. A positive floor handles coincident directions. Rounded duplicates are removed when enough distinct survivors remain, preserving the requested size even on constant objectives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nsga2sdr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_nsga2sdr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_nsga2sdr.py) · [Catalogue](index.md)
