# MSOPS-II

**Generate target directions and compare solutions with their best valid competitors.** MSOPS-II combines weighted min–max and vector-angle distance scaling. Increase `power` to penalize angular errors more strongly. The mating archive `guides` is maintained separately from the returned population.

## Example

Run `python examples/algorithms/exam_msops2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MSOPS2, FloatVar, Problem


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

    # power=100 is the usual angular exponent. Try a smaller value to make target alignment less
    # strict.
    model = MSOPS2(epoch=5, pop_size=24, seed=42, power=100)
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

[E. J. Hughes, MSOPS-II: A general-purpose many-objective optimiser, Proceedings of the IEEE Congress on Evolutionary Computation, 2007, 3944-3951](https://doi.org/10.1109/CEC.2007.4424985).

The supplied VADS expression takes a dot product with unnormalized reciprocal weights and scales using infeasible competitors too. Equations 3 and 5 require valid competitors and a unit target. MetaMoo evaluates the ratios in log space, keeps the archive tournament aligned to the corresponding parent and penalizes positive residuals only. A least-violating guide supports an initially infeasible run.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/msops2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_msops2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_msops2.py) · [Catalogue](index.md)
