# MOMBI-II

**Rank by the best R2 scalarization position and adapt normalization from nadir history.** `record_size` determines how many generations are remembered. `alpha` triggers a shared upper bound when any recorded variance is high. `epsilon` guards small axis ranges.

## Example

Run `python examples/algorithms/exam_mombi2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOMBI2, FloatVar, Problem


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

    # A window of five generations smooths the reference update. alpha is a variance threshold, so
    # adjust it when changing objective units.
    model = MOMBI2(epoch=8, pop_size=24, seed=42, record_size=5, alpha=0.5)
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

[R. Hernandez Gomez and C. A. Coello Coello, Improved metaheuristic based on the R2 indicator for many-objective optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2015, 679-686](https://doi.org/10.1145/2739480.2754776).

Algorithm 1 of the GECCO paper calls for per-objective variance across a window and a shared maximum in the high-variance case. The supplied file uses a one-step difference and a componentwise reset. MetaMoo follows the published window rule and uses safe denominators for axial weights and collapsed ranges.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mombi2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mombi2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mombi2.py) · [Catalogue](index.md)
