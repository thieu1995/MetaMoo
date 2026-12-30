# RVEA-iGNG

**Adapt reference vectors by learning the occupied front geometry.** `alpha` controls how quickly the angular penalty increases. `interval` sets the number of training samples between graph insertions. A bounded set of unique nondominated observations supplies training data. Selection can return fewer than `pop_size` designs when directions are empty.

## Example

Run `python examples/algorithms/exam_rveaigng.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, RVEAiGNG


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

    # A smaller insertion interval lets this short run add nodes. Inspect model.vectors to see which
    # directions were learned.
    model = RVEAiGNG(epoch=5, pop_size=24, seed=42, interval=8, alpha=2)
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

[Q. Liu, Y. Jin, M. Heiderich, T. Rodemann, and G. Yu, An adaptive reference vector-guided evolutionary algorithm using growing neural gas for many-objective optimization of irregular problems, IEEE Transactions on Cybernetics, 2022, 52(5): 2698-2711](https://doi.org/10.1109/TCYB.2020.3020630).

The algorithm of Liu et al. initializes on occupied directions and extrapolates boundary nodes of a growing graph. We track inactivity by samples since the last nearest-pair match, replacing the source's unchanged aggregate edge age. A final freeze augments the directions with archive rays. Overflow is trimmed by extremes and maximin distance.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rveaigng.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rveaigng.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rveaigng.py) · [Catalogue](index.md)
