# S-NSGA-II

**Sample sparse stripes and vary values separately from zero patterns.** Use continuous decision variables whose intervals include zero. `sparsity` gives the endpoints of the initial zero fraction. S-SBX exchanges mismatched support entries between siblings. S-PM perturbs nonzero values and occasionally changes the target zero fraction.

## Example

Run `python examples/algorithms/exam_snsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=100)

    # Start with 70% to 95% zeros. The sparse operators evolve both support and active values.
    model = SNSGA2(epoch=5, pop_size=24, seed=42, sparsity=(0.7, 0.95))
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

[I. Kropp, A. Pouyan Nejadhashemi, and K. Deb, Improved evolutionary operators for sparse large-scale multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3256183).

The authors identify VSSPS, S-SBX and S-PM. We use contiguous stripes of varying widths, wrapping at the dimension boundary without the snapshot’s gap filling. The MATLAB swap routine indexes scalar bounds by variable positions. We exchange a random fraction of mismatches directly. Sampling is masked before evaluation and a final odd child is handled without changing the budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/snsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_snsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_snsga2.py) · [Catalogue](index.md)
