# CLIA

**Cascade clustering with incremental reference learning.** Frontier points seed queues along occupied directions. Dominated points join the nearest center. After `patience` stable generations a Gaussian support vector classifier ranks a denser simplex.

## Example

Run `python examples/algorithms/exam_clia.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import CLIA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Small patience lets this short DTLZ2 run adapt directions after two stable generations.
    model = CLIA(epoch=5, pop_size=24, seed=42, patience=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
```

## Reference and implementation review

[H. Ge, M. Zhao, L. Sun, Z. Wang, G. Tan, Q. Zhang, and C. L. P. Chen, A many-objective evolutionary algorithm with two interacting processes: Cascade clustering and reference point incremental learning, IEEE Transactions on Evolutionary Computation, 2019, 23(4): 572-586](https://doi.org/10.1109/TEVC.2018.2874465).

The supplied cascade uses the mean objective plus five times perpendicular distance. We retain this score and use a bounded replay of active and inactive directions with a regularized-bias SVM, replacing the external incremental solver. Maximin spacing breaks excess center ties. No separate terminal crowding archive is used.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/clia.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_clia.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_clia.py) · [Catalogue](index.md)
