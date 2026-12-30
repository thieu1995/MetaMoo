# MOEA-D-M2M

**Solve angular subregions as cooperating multiobjective problems.** `groups` specifies the number of directions, with `ref_dirs` for custom vectors. Group sizes differ by at most one so the requested population and evaluation budget are preserved. Sparse groups sample from the full pool, while crowded groups select by rank and crowding. Continuous variation shrinks with progress.

## Example

Run `python examples/algorithms/exam_moead_m2m.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEADM2M
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use five angular regions. Each region maintains its own multi-objective subpopulation.
    model = MOEADM2M(epoch=5, pop_size=30, seed=42, groups=5)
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

[H. Liu, F. Gu, and Q. Zhang, Decomposition of a multiobjective optimization problem into a number of simple multiobjective subproblems, IEEE Transactions on Evolutionary Computation, 2014, 18(3): 450-455](https://doi.org/10.1109/TEVC.2013.2281533).

Algorithm 1 samples mates within the same group. The snapshot draws globally with probability 0.7, which can be requested with `global_rate=0.7`. The default follows the local rule. Algorithm 2 supports random completion of undersized groups. We retain the MATLAB time-dependent genetic operator and translate negative objective columns before angular association as suggested by the paper's nonnegativity assumption.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_m2m.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_m2m.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_m2m.py) · [Catalogue](index.md)
