# NSGA-III

**Reference-line niching after non-dominated sorting.** Choose `n_divisions` for a simplex lattice or pass an explicit `ref_dirs` matrix. The solver fills underrepresented directions first. For an empty niche the closest candidate wins, while in populated niches selection is random. Inspect `model.ideal` for the running feasible ideal in minimization coordinates. Each update evaluates one population.

## Example

Run `python examples/algorithms/exam_nsga3.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import NSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Three divisions in five objectives give 35 reference directions, one per population slot.
    model = NSGA3(epoch=5, pop_size=35, seed=42, n_divisions=3)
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

[K. Deb and H. Jain, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part I: Solving problems with box constraints, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 577-601](https://doi.org/10.1109/TEVC.2013.2281535).

Algorithms 2–4 of Part I describe intercept fitting, association and niching. The MATLAB code adds feasibility tournaments and tracks the best feasible coordinates seen so far. We use random mating on box problems, replacing the 0.2.0 rank tournament. When no feasible point exists the local ideal is used for scaling. MATLAB's NaN-only intercept check can miss infinite or non-positive intercepts. MetaMoo uses the observed spans in these cases and preserves the requested population size independently of the direction count.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga3.py) · [Catalogue](index.md)
