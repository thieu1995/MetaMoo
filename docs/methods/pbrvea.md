# PB-RVEA

**Pareto-rank trial points by predicted convergence and novelty.** `initial` defaults to N Latin hypercube points. `inner` controls the number of surrogate generations per epoch. The number of new evaluations varies with the size of the nondominated indicator front. Inspect `evaluated` to recover all expensive observations.

## Example

Run `python examples/algorithms/exam_pbrvea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import PBRVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=3)

    # Four surrogate generations precede each real batch chosen for convergence and novelty.
    model = PBRVEA(epoch=4, pop_size=18, seed=42, inner=4)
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

[Z. Song, H. Wang, and H. Xu, A framework for expensive many-objective optimization with Pareto-based bi-indicator infill sampling criterion. Memetic Computing, 2022, 14: 179-191](https://doi.org/10.1007/s12293-021-00351-8).

The published abstract confirms treating convergence and diversity as two objectives. The exact indicators are taken from the supplied implementation. It depends on an archive helper located in K-RVEA and may evaluate an existing decision again. We share that selection mechanism in Python, filter already sampled decisions and fit constant-trend Kriging on the full history. Distances use a shared normalization with zero-range safeguards.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pbrvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pbrvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pbrvea.py) · [Catalogue](index.md)
