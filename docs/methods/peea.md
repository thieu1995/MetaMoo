# PeEA

**Estimate front curvature and reward solutions separated by dimensional margin.** PeEA switches between sum and maximum scalarization. It protects axis extremes and prunes the weaker member of a crowded angular pair. Use it on unconstrained many-objective problems.

## Example

Run `python examples/algorithms/exam_peea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import PeEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Set n_objs to change the dimension used in curvature estimation. Choose pop_size above that
    # count to leave room for interior points.
    model = PeEA(epoch=5, pop_size=24, seed=42)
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

[L. Li, G. G. Yen, A. Sahoo, L. Chang, and T. Gu, On the estimation of pareto front and dimensional similarity in many-objective evolutionary algorithm, Information Sciences, 2021, 563: 375-400](https://doi.org/10.1016/j.ins.2021.03.008).

The MATLAB key-point loop repeats one scalarization and indexes the resulting matrix as a vector. MetaMoo evaluates the entire normalized cost vector at the diagonal key point. Its Euclidean length times the square root of M determines the switch. The margin measure and square-root neighbor index follow the supplied code. Collapsed axes use safe scales.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/peea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_peea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_peea.py) · [Catalogue](index.md)
