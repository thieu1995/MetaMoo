# MOEA-D-EGO

**Optimize expected improvement for many subproblems with local Gaussian processes.** `initial` defaults to 11D − 1. `pop_size` sets the number of decomposition weights. Fit each local predictor on at most `local` observations and add a cluster for each `stride` additional points. Each epoch evaluates at most `batch` new sites after `inner` surrogate sweeps.

## Example

Run `python examples/algorithms/exam_moeadego.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEADEGO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=3)

    # Use four cheap DE sweeps to propose three distinct sites for true evaluation per epoch.
    model = MOEADEGO(epoch=3, pop_size=18, seed=42, initial=20, batch=3, inner=4, local=16)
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

[Q. Zhang, W. Liu, E. Tsang, and B. Virginas, Expensive multiobjective optimization by MOEA/D with Gaussian process model, IEEE Transactions on Evolutionary Computation, 2010, 14(3): 456-474](https://doi.org/10.1109/TEVC.2009.2033671).

The paper maximizes expected improvement per subproblem using fuzzy cluster models. The MATLAB helper sorts negative distances and takes the farthest training samples. It also optimizes predicted scalar values before using a shared improvement threshold. We fit on nearest observations, use a separate incumbent per weight and optimize improvement directly. The Gaussian maximum approximation includes the joint deviation factor in the second moment. We cluster distinct trials for batch selection and use a common fixed observed ideal per epoch.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeadego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeadego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeadego.py) · [Catalogue](index.md)
