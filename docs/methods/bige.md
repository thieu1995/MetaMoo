# BiGE

**Balance proximity and crowding with a second two-goal Pareto sort.** Mating compares normalized proximity and sharing penalties. Survival first accepts complete Pareto fronts in the original objectives and re-ranks the splitting front in the two goals. Neighborhood radius is N raised to −1/M. A seed controls both tournament ties and symmetric sharing ties.

## Example

Run `python examples/algorithms/exam_bige.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import BiGE
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Rank solutions by two quantities, proximity to the ideal and crowding among neighbors.
    model = BiGE(epoch=5, pop_size=24, seed=42)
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

[M. Li, S. Yang, and X. Liu, Bi-goal evolution for many-objective optimization problems, Artificial Intelligence, 2015, 228: 45-65](https://doi.org/10.1016/j.artint.2015.06.007).

The sharing-function discussion immediately following the paper’s worked example assigns complementary multipliers of 0.5 and 1.5 at equal proximity. MATLAB gives both members 0.5 in that case. We draw one winner per tied pair as specified by the authors. Range normalization treats constant columns as zero.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bige.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bige.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bige.py) · [Catalogue](index.md)
