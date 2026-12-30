# CLIA

**Cascade clustering with incremental reference learning.** Frontier points seed queues along occupied directions. Dominated points join the nearest center. After `patience` stable generations a Gaussian support vector classifier ranks a denser simplex.

## Example

Run `python examples/algorithms/exam_clia.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CLIA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # Small patience lets this short run adapt directions after two stable generations.
    model = CLIA(epoch=5, pop_size=24, seed=42, patience=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Minimize the longest walk among the nondominated locations found.
    site = min(front, key=lambda a: max(a.objectives))
    print("Pickup coordinates", site.solution.round(3))
    print("Walking distances by district", site.objectives.round(3))
```

## Reference and implementation review

[H. Ge, M. Zhao, L. Sun, Z. Wang, G. Tan, Q. Zhang, and C. L. P. Chen, A many-objective evolutionary algorithm with two interacting processes: Cascade clustering and reference point incremental learning, IEEE Transactions on Evolutionary Computation, 2019, 23(4): 572-586](https://doi.org/10.1109/TEVC.2018.2874465).

The supplied cascade uses the mean objective plus five times perpendicular distance. We retain this score and use a bounded replay of active and inactive directions with a regularized-bias SVM, replacing the external incremental solver. Maximin spacing breaks excess center ties. No separate terminal crowding archive is used.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/clia.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_clia.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_clia.py) · [Catalogue](index.md)
