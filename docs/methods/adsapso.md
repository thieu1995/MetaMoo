# ADSAPSO

**Select informative variables and run a surrogate swarm in the reduced space.** `initial` controls the Latin design, `beta` the retained fraction of variables, `inner` the predicted swarm iterations and `batch` the true evaluations per epoch. The training set contains up to 200 elite observations. The example uses a short budget for demonstration.

## Example

Run `python examples/algorithms/exam_adsapso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ADSAPSO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 2
    n_queues = 26

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Keep 40% of the variables. Six cheap swarm steps precede each batch of four true evaluations.
    model = ADSAPSO(epoch=3, pop_size=24, seed=42, initial=32, batch=4, inner=6, beta=0.4)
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
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[J. Lin, C. He and R. Cheng, Adaptive dropout for high-dimensional expensive multiobjective optimization, Complex & Intelligent Systems 8, 271–285 (2022)](https://doi.org/10.1007/s40747-021-00362-5).

Algorithms 1 and 2 describe mean-based dropout, RBF optimization, late mutation and replacement in elite solutions. The MATLAB loop filters its guide array without restoring one guide per particle. We refresh and resample the predicted front at every inner step, clip reduced variables before prediction and use the true evaluation count for the 75% mutation threshold. We break tied feature ranks stably and use least squares to handle singular designs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/adsapso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_adsapso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_adsapso.py) · [Catalogue](index.md)
