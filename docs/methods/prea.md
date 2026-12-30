# PREA

**Estimate a promising region using directed relative improvements.** PREA chooses a partner for every parent from the indicator matrix or by random sampling. If the first front overflows, it estimates a box and then prunes nearby solutions inside that box.

## Example

Run `python examples/algorithms/exam_prea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import PREA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # local=0.7 uses the best relative-improvement partner with 70% probability. The remaining
    # matings sample the population.
    model = PREA(epoch=5, pop_size=24, seed=42, local=0.7)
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

[J. Yuan, H.-L. Liu, F. Gu, Q. Zhang and Z. He. Investigating the properties of indicators and an evolutionary many-objective algorithm using promising regions. IEEE Transactions on Evolutionary Computation, 2021, 25(1), 75–86](https://doi.org/10.1109/TEVC.2020.2999100).

The supplied two-pass selection is consistent with a promising region followed by diversity maintenance. To avoid cancellation near a diagonal, Python measures Euclidean distance after removing each vector's mean component. Signed indicator values are recomputed over the survivors after each deletion. Use on unconstrained problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/prea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_prea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_prea.py) · [Catalogue](index.md)
