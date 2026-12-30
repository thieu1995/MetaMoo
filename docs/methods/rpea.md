# RPEA

**Shift sparsely populated front points and match survivors to the resulting targets.** `alpha` controls the fraction of the population sampled per objective and `delta` the shift as a fraction of the parental range. Lower signed Tchebycheff distance is preferred.

## Example

Run `python examples/algorithms/exam_rpea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RPEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # A delta of 0.1 moves each target toward improvement by 10% of one objective's current range.
    model = RPEA(epoch=5, pop_size=24, seed=42, alpha=0.4, delta=0.1)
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

[Y. Liu, D. Gong, X. Sun, and Y. Zhang, Many-objective evolutionary optimization based on reference points, Applied Soft Computing, 2017, 50: 344-355](https://doi.org/10.1016/j.asoc.2016.11.009).

The supplied implementation uses per-coordinate crowding followed by nondominated target filtering and a signed distance. These steps are retained. The Python version guards zero ranges and restarts target assignment only after each target has been used. Environmental selection assumes an unconstrained problem.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rpea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rpea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rpea.py) · [Catalogue](index.md)
