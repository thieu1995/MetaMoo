# RSEA

**Balance convergence and diversity on a two-dimensional radial grid.** Each objective acts as an anchor around a circle. Grid tournaments favor sparse cells, then compare distance to the ideal. `pop_size` sets the grid resolution to its square root rounded up.

## Example

Run `python examples/algorithms/exam_rsea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RSEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Try five objectives to see the effect of projecting a higher-dimensional front into a 2D grid.
    # Increasing epoch also delays the shift toward diversity.
    model = RSEA(epoch=5, pop_size=24, seed=42)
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

[C. He, Y. Tian, Y. Jin, X. Zhang, and L. Pan, A radial space division based evolutionary algorithm for many-objective optimization, Applied Soft Computing, 2017, 61: 603-621](https://doi.org/10.1016/j.asoc.2017.08.024).

The radar projection, cell-first tournaments and quadratic convergence schedule follow the supplied approach. New children can improve on the old ideal, so the split uses an updated lower bound. Zero-mass points project to the center. Axis extremes only fill available slots, avoiding population growth when many axes compete for the last slot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rsea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rsea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rsea.py) · [Catalogue](index.md)
