# MaOEA-R&D

**Find target points in balanced groups and spread solutions inside their objective bounds.** MaOEA-RD spends the first half of the run locating objective extremes, perturbs the targets, then improves diversity. Use `pop_size` at least equal to the objective count. The restart evaluates N − M new points.

## Example

Run `python examples/algorithms/exam_maoeard.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MaOEARD
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Set epoch to an even number for equally long stages. Inspect model.targets after solve() to
    # see the estimated objective extremes.
    model = MaOEARD(epoch=6, pop_size=24, seed=42)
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

[Z. He and G. G. Yen, Many-objective evolutionary algorithm: Objective space reduction and diversity improvement, IEEE Transactions on Evolutionary Computation, 2016, 20(1): 145-160](https://doi.org/10.1109/TEVC.2015.2433266).

The MATLAB code rounds the population upward to equalize groups and can change the evaluation budget. Here extra slots go to the first groups. The target box, edge midpoints, perturbation and inside/outside cases follow the two-stage design. Closest pairs are recomputed after each removal and zero ranges are safe. Intended for unconstrained real-valued problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/maoeard.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_maoeard.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_maoeard.py) · [Catalogue](index.md)
