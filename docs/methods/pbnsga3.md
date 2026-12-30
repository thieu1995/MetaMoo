# PB-NSGA-III

**Use a Pareto front of convergence and novelty to select expensive evaluations.** `initial` is the Latin sample count, defaulting to `pop_size`. Each epoch runs `inner` NSGA-III iterations on Kriging predictions, then evaluates only new candidates selected by the bi-indicator rule. Batch sizes vary. Use continuous, box-bounded problems.

## Example

Run `python examples/algorithms/exam_pbnsga3.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import PBNSGA3, FloatVar, Problem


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

    # Fit on 24 observations, then run four predicted NSGA-III updates before selecting new designs.
    model = PBNSGA3(epoch=3, pop_size=16, seed=42, initial=24, inner=4)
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

[Z. Song, H. Wang, and H. Xu, A framework for expensive many-objective optimization with Pareto-based bi-indicator infill sampling criterion. Memetic Computing, 2022, 14: 179-191](https://doi.org/10.1007/s12293-021-00351-8).

The paper presents a generic bi-indicator framework and studies a reference-vector instantiation. The snapshot instantiates it with NSGA-III. Both indicator distances are measured after joint normalization. We reuse MetaMoo’s Kriging, intercept normalization and niche selector, exclude previously evaluated designs before the indicator sort and sample one replacement if none remain. Only true evaluations reach the public archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/pbnsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_pbnsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_pbnsga3.py) · [Catalogue](index.md)
