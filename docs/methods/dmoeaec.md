# DMOEA-eC

**Rotate the primary objective and treat the remaining costs as epsilon constraints.** The grid specifies upper bounds on M − 1 normalized costs. `interval` is the fraction of the run between primary-objective draws. Utility tournaments favor improving subproblems. `archive` contains spaced nondominated trade-offs. This method is designed for otherwise unconstrained problems.

## Example

Run `python examples/algorithms/exam_dmoeaec.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import DMOEAeC
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Choose interval=0.2 to draw a primary objective roughly five times during a longer run. Each
    # epoch divides its trials among five batches.
    model = DMOEAeC(epoch=5, pop_size=25, seed=42, interval=0.2)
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

[J. Chen, J. Li, and B. Xin, DMOEA-eC: Decomposition-based multiobjective evolutionary algorithm with the e-constraint framework, IEEE Transactions on Evolutionary Computation, 2017, 21(5): 714-730](https://doi.org/10.1109/TEVC.2017.2671462).

The supplied assignment divides by a slack sum that can be zero at an exact grid point. Here the tightest satisfied box wins directly. The grid is sampled evenly in index space when its size exceeds N and neighborhoods contain at least two donors. The five batches partition N trials, including remainders. Archive extremes precede maximin completion.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dmoeaec.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dmoeaec.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dmoeaec.py) · [Catalogue](index.md)
