# AR-MOEA

**Adapt reference rays with an archive and enhanced inverted generational distance.** AR-MOEA retains directions that cover feasible trade-offs and fills gaps with angularly separated archive members. Inspect `references` for the current rays and `samples` for their supporting cost vectors.

## Example

Run `python examples/algorithms/exam_armoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import ARMOEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Set pop_size to control the initial number of rays. AR-MOEA adapts these to the feasible front
    # at every generation.
    model = ARMOEA(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, R. Cheng, X. Zhang, and Y. Jin, An indicator-based multiobjective evolutionary algorithm with reference point adaptation for better versatility, IEEE Transactions on Evolutionary Computation, 2018, 22(4): 609-622](https://doi.org/10.1109/TEVC.2017.2749619).

The supplied algorithm uses projected distances and recomputes the enhanced IGD effect after each deletion. Its mating loop subtracts the runner-up distance where the environmental loop adds it. Both Python phases use the actual indicator after removal, including the change in the set of noncontributors. A missing feasible archive falls back to violation tournaments. Constant coordinates use unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/armoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_armoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_armoea.py) · [Catalogue](index.md)
