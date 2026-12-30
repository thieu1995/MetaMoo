# CA-MOEA

**Fit reference points to irregular fronts with Ward clustering.** Complete fronts survive first. CA-MOEA uses normalized extrema and cluster means to choose from the last front. Each occupied reference receives a representative before secondary sampling.

## Example

Run `python examples/algorithms/exam_camoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CAMOEA, FloatVar, Problem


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

    # Use enough individuals to leave room for both axis extremes and cluster centers. The cluster
    # count adjusts to the remaining slots.
    model = CAMOEA(epoch=5, pop_size=24, seed=42)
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

[Y. Hua, Y. Jin, K. Hao, A clustering-based adaptive evolutionary algorithm for multiobjective optimization with irregular Pareto fronts, IEEE Transactions on Cybernetics, 2019, 49(7): 2758-2770](https://doi.org/10.1109/TCYB.2018.2834466).

The reference generation and distance-based selection reflect the paper's adaptive clustering design. The MATLAB loop assumes that a maximum cluster count always yields that count. SciPy's Ward tree is cut by count and means are taken only for occupied groups. Flat objectives normalize to zero. Secondary sampling uses the supplied group-size threshold of three.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/camoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_camoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_camoea.py) · [Catalogue](index.md)
