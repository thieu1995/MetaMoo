# SPEA2+SDE

**Shifted neighborhood density for many-objective SPEA2.** For each focal point i, a neighbor j contributes only its positive cost differences. The resulting distance matrix is directional. Both the density term and iterative truncation use it. A point dominated by its neighbor sees distance zero to that neighbor. `archive_size` defaults to `pop_size`, which is also the number of evaluations per update. Scale objectives to comparable units.

## Example

Run `python examples/algorithms/exam_spea2_sde.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SPEA2SDE
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Shift neighbors before estimating density to penalize solutions with poor convergence.
    model = SPEA2SDE(epoch=5, pop_size=24, seed=42)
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

[M. Li, S. Yang, and X. Liu, Shift-based density estimation for Pareto-based algorithms in many-objective optimization, IEEE Transactions on Evolutionary Computation, 2014, 18(3): 348-365](https://bura.brunel.ac.uk/bitstream/2438/12061/1/Fulltext.pdf).

Li, Yang and Liu shift a neighbor’s better coordinates to the focal values for minimization. Both MATLAB distance calculations implement that direction, with self excluded. The Python implementation shares one directed matrix between fitness and truncation and uses the original strength scores. The matrix is accumulated one objective at a time to avoid a population by population by objectives tensor.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/spea2_sde.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_spea2_sde.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_spea2_sde.py) · [Catalogue](index.md)
