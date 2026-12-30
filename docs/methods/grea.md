# GrEA

**Use grid dominance, neighborhood crowding and cell position for selection.** `divisions` specifies the number of intervals per objective. The default follows the dimension-dependent grid in the source. Tournaments check Pareto and grid dominance, then neighborhood crowding. In the splitting front each choice increases nearby ranks to discourage repeated selection.

## Example

Run `python examples/algorithms/exam_grea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import GrEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Split each objective axis into eight intervals to estimate density without a full grid array.
    model = GrEA(epoch=5, pop_size=24, seed=42, divisions=8)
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

[S. Yang, M. Li, X. Liu, and J. Zheng, A grid-based evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2013, 17(5): 721-736](https://doi.org/10.1109/TEVC.2012.2227145).

The paper’s three-level ordering and penalties M+2 for the same cell, M for grid dominance and up to M−1 for neighbors agree with the MATLAB routines. We propagate the largest neighbor penalty to grid-dominated points and give constant objective columns zero cell offset. The original population order is independent of tournament outcome categories.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/grea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_grea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_grea.py) · [Catalogue](index.md)
