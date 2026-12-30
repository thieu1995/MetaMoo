# SparseEA2

**Link ordered group mutation to sparse mask updates.** `groups` partitions each offspring’s coordinates by value after crossover. One group receives a shared polynomial mutation draw. The mask mutation tournament is restricted to that same group. SparseEA’s one-coordinate initialization is shared.

## Example

Run `python examples/algorithms/exam_sparseea2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SparseEA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=48)

    # Probe twice per variable. Mutation changes values and masks within one of four groups.
    model = SparseEA2(epoch=5, pop_size=24, seed=42, groups=4, probes=2)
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

[Y. Zhang, Y. Tian, and X. Zhang, Improved SparseEA for sparse large-scale multi-objective optimization problems, Complex & Intelligent Systems, 2021](https://doi.org/10.1007/s40747-021-00553-0).

The article’s Figure 4 and the MATLAB grouped operator align on the ordering, shared random variate and restriction of the mask tournament. We limit the group count to the dimension so short vectors do not acquire empty groups. On binary-only inputs we preserve the supplied crossover-only mask variation and skip real mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sparseea2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sparseea2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sparseea2.py) · [Catalogue](index.md)
