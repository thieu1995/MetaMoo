# NSGA-III

**Reference-line niching after non-dominated sorting.** Choose `n_divisions` for a simplex lattice or pass an explicit `ref_dirs` matrix. The solver fills underrepresented directions first. For an empty niche the closest candidate wins, while in populated niches selection is random. Inspect `model.ideal` for the running feasible ideal in minimization coordinates. Each update evaluates one population.

## Example

Run `python examples/algorithms/exam_nsga3.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import NSGA3, FloatVar, Problem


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

    # Three divisions in five objectives give 35 reference directions, one per population slot.
    model = NSGA3(epoch=5, pop_size=35, seed=42, n_divisions=3)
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

[K. Deb and H. Jain, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part I: Solving problems with box constraints, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 577-601](https://doi.org/10.1109/TEVC.2013.2281535).

Algorithms 2–4 of Part I describe intercept fitting, association and niching. The MATLAB code adds feasibility tournaments and tracks the best feasible coordinates seen so far. We use random mating on box problems, replacing the 0.2.0 rank tournament. When no feasible point exists the local ideal is used for scaling. MATLAB's NaN-only intercept check can miss infinite or non-positive intercepts. MetaMoo uses the observed spans in these cases and preserves the requested population size independently of the direction count.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_nsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_nsga3.py) · [Catalogue](index.md)
