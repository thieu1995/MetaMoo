# GFM-MOEA

**Guide selection by a fitted power surface.** Every `frequency` fraction of the run, fit one exponent and one scale per objective to the previous first front. `theta` weights signed distance to that surface against spacing between projected neighbours.

## Example

Run `python examples/algorithms/exam_gfmmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import GFMMOEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Set frequency to zero to refit every generation. Increase theta to favour convergence over
    # spacing.
    model = GFMMOEA(epoch=5, pop_size=24, seed=42, theta=0.2, frequency=0.25)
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

[Y. Tian, X. Zhang, R. Cheng, C. He, and Y. Jin, Guiding evolutionary multi-objective optimization with generic front modeling, IEEE Transactions on Cybernetics, 2020, 50(3): 1106-1119](https://doi.org/10.1109/TCYB.2018.2883914).

The generic model and the two selection terms match Tian et al. The supplied radial gradient iteration accepts updates using a population-wide error. Here each nonzero ray is intersected independently by bisection. Bounded least squares keeps parameters positive, the ideal maps to itself and protection of extremes relaxes if they alone exceed the capacity.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gfmmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gfmmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gfmmoea.py) · [Catalogue](index.md)
