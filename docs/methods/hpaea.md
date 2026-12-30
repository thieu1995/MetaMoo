# hpaEA

**Identify promising points using local hyperplanes.** When the first front overflows, form a local plane through the immediate predecessor in each objective. Promising survivors participate in the next mating pool. Reference directions and late objective bins promote coverage.

## Example

Run `python examples/algorithms/exam_hpaea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, HpaEA, Problem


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

    # Check model.promising after solve() for indices of the survivors invited to the next mating
    # pool.
    model = HpaEA(epoch=5, pop_size=24, seed=42)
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

[H. Chen, Y. Tian, W. Pedrycz, G. Wu, R. Wang, and L. Wang, Hyperplane assisted evolutionary algorithm for many-objective optimization problems, IEEE Transactions on Cybernetics, 2020, 50(7): 3367-3380](https://doi.org/10.1109/TCYB.2019.2899225).

Chen et al. use local hyperplanes to guide selection. In the supplied routine the determinant check skips negative orientations and two neighbours are excluded by row number. This implementation checks rank, accepts either orientation and limits even an oversized set of preferred solutions to the requested population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/hpaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_hpaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_hpaea.py) · [Catalogue](index.md)
