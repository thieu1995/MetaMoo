# DMOEA-eC

**Rotate the primary objective and treat the remaining costs as epsilon constraints.** The grid specifies upper bounds on M − 1 normalized costs. `interval` is the fraction of the run between primary-objective draws. Utility tournaments favor improving subproblems. `archive` contains spaced nondominated trade-offs. This method is designed for otherwise unconstrained problems.

## Example

Run `python examples/algorithms/exam_dmoeaec.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import DMOEAeC, FloatVar, Problem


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

    # Choose interval=0.2 to draw a primary objective roughly five times during a longer run. Each
    # epoch divides its trials among five batches.
    model = DMOEAeC(epoch=5, pop_size=25, seed=42, interval=0.2)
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

[J. Chen, J. Li, and B. Xin, DMOEA-eC: Decomposition-based multiobjective evolutionary algorithm with the e-constraint framework, IEEE Transactions on Evolutionary Computation, 2017, 21(5): 714-730](https://doi.org/10.1109/TEVC.2017.2671462).

The supplied assignment divides by a slack sum that can be zero at an exact grid point. Here the tightest satisfied box wins directly. The grid is sampled evenly in index space when its size exceeds N and neighborhoods contain at least two donors. The five batches partition N trials, including remainders. Archive extremes precede maximin completion.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/dmoeaec.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_dmoeaec.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_dmoeaec.py) · [Catalogue](index.md)
