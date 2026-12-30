# RPD-NSGA-II

**Refine nondominated layers by PBI competition within reference directions.** Provide one `ref_dirs` row per particle, or use an automatically generated simplex. `penalty` scales the perpendicular part of the boundary intersection score. Short perpendicular distances break final-front and mating ties.

## Example

Run `python examples/algorithms/exam_rpdnsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RPDNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # A penalty of five favors solutions close to their own reference direction.
    model = RPDNSGA2(epoch=5, pop_size=24, seed=42, penalty=5)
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

[M. Elarbi, S. Bechikh, A. Gupta, L. B. Said, and Y. S. Ong, A new decomposition-based NSGA-II for many-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2018, 48(7): 1191-1210](https://doi.org/10.1109/TSMC.2017.2654301).

The original reference-point dominance relation orders nondominated candidates sharing a direction. The MATLAB scan interleaves Pareto and regional comparisons and can ignore candidates already marked earlier in the pass. We first find the currently nondominated set and then take all tied best PBI scores per direction. As in MATLAB, maximal first-front coordinates are protected by zeroing their distances.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rpdnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rpdnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rpdnsga2.py) · [Catalogue](index.md)
