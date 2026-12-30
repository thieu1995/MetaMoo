# LMPFE

**Fit separate power surfaces to different parts of the evolving Pareto front.** `regions` caps the number of local models. `frequency` is the fraction of the run between fits, with zero requesting a fit each epoch. `theta` balances approximation and projected spacing.

## Example

Run `python examples/algorithms/exam_lmpfe.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import LMPFE
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Three local models allow different parts of the front to curve differently. Set regions=1 for
    # a single global fit.
    model = LMPFE(epoch=5, pop_size=24, seed=42, regions=3, frequency=0.2)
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

[Y. Tian, L. Si, X. Zhang, K. C. Tan, and Y. Jin, Local model based Pareto front estimation for multi-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2023, 53(1): 623-634](https://doi.org/10.1109/TSMC.2022.3186546).

The supplied allocation routine starts with no assigned rows and tests only previously assigned rows, effectively using the nearest center alone. Here a point first considers covering regions, falling back to the nearest center. Local exponents use bounded least squares. Ray intersections use bisection and the spacing calculation tolerates one neighbor. Unsplit coincident groups need fewer models.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lmpfe.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lmpfe.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lmpfe.py) · [Catalogue](index.md)
