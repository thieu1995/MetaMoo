# PICEA-g

**Coevolve candidate solutions and aspirational objective vectors.** A goal is met when every cost is at or below the target. Solutions share credit for each goal. Goals met by exactly one candidate receive the highest fitness. `n_goals` defaults to 100 per objective.

## Example

Run `python examples/algorithms/exam_piceag.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import PICEAg
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Try more goals to sample user preferences more densely. The goals are generated internally and
    # never call the objective function.
    model = PICEAg(epoch=5, pop_size=24, seed=42, n_goals=40)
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

[R. Wang, R. C. Purshouse, and P. J. Fleming, Preference-inspired coevolutionary algorithms for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2013, 17(4): 474-494](https://doi.org/10.1109/TEVC.2012.2204264).

The supplied code generates NGoal vectors but retains only N after selection. Python preserves the configured goal count independently of population size. A range-based margin avoids reversed sampling bounds with negative costs. The archive uses MetaMoo's normalized nearest-neighbor truncation and only contains nondominated solutions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/piceag.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_piceag.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_piceag.py) · [Catalogue](index.md)
