# MaOEA-R&D

**Find target points in balanced groups and spread solutions inside their objective bounds.** MaOEA-RD spends the first half of the run locating objective extremes, perturbs the targets, then improves diversity. Use `pop_size` at least equal to the objective count. The restart evaluates N − M new points.

## Example

Run `python examples/algorithms/exam_maoeard.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MaOEARD, Problem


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

    # Set epoch to an even number for equally long stages. Inspect model.targets after solve() to
    # see the estimated objective extremes.
    model = MaOEARD(epoch=6, pop_size=24, seed=42)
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

[Z. He and G. G. Yen, Many-objective evolutionary algorithm: Objective space reduction and diversity improvement, IEEE Transactions on Evolutionary Computation, 2016, 20(1): 145-160](https://doi.org/10.1109/TEVC.2015.2433266).

The MATLAB code rounds the population upward to equalize groups and can change the evaluation budget. Here extra slots go to the first groups. The target box, edge midpoints, perturbation and inside/outside cases follow the two-stage design. Closest pairs are recomputed after each removal and zero ranges are safe. Intended for unconstrained real-valued problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/maoeard.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_maoeard.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_maoeard.py) · [Catalogue](index.md)
