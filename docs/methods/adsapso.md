# ADSAPSO

**Select informative variables and run a surrogate swarm in the reduced space.** `initial` controls the Latin design, `beta` the retained fraction of variables, `inner` the predicted swarm iterations and `batch` the true evaluations per epoch. The training set contains up to 200 elite observations. The example uses a short budget for demonstration.

## Example

Run `python examples/algorithms/exam_adsapso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import ADSAPSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=50)

    # Keep 40% of the variables. Six cheap swarm steps precede each batch of four true evaluations.
    model = ADSAPSO(epoch=3, pop_size=24, seed=42, initial=32, batch=4, inner=6, beta=0.4)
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

[J. Lin, C. He and R. Cheng, Adaptive dropout for high-dimensional expensive multiobjective optimization, Complex & Intelligent Systems 8, 271–285 (2022)](https://doi.org/10.1007/s40747-021-00362-5).

Algorithms 1 and 2 describe mean-based dropout, RBF optimization, late mutation and replacement in elite solutions. The MATLAB loop filters its guide array without restoring one guide per particle. We refresh and resample the predicted front at every inner step, clip reduced variables before prediction and use the true evaluation count for the 75% mutation threshold. We break tied feature ranks stably and use least squares to handle singular designs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/adsapso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_adsapso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_adsapso.py) · [Catalogue](index.md)
