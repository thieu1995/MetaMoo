# SPEA-R

**Local and global strength in angular subregions.** Each parent mates with the closest of `candidates` other random members in objective space (default 20, capped at N−1). A singleton region is protected from global strength penalties. Survival takes the best member per occupied region in rounds. For three or more objectives choose `layers=k` for 1 + M k(k+3)/2 directions. By default use the smallest k covering the population. Two objectives use N uniform directions. One update costs N evaluations.

## Example

Run `python examples/algorithms/exam_spear.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SPEAR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Three layers of directions define regions for local and global strength comparisons.
    model = SPEAR(epoch=5, pop_size=28, seed=42, layers=3)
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

[S. Jiang and S. Yang, A strength Pareto evolutionary algorithm based on reference direction for multiobjective and many-objective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(3): 329-346](https://doi.org/10.1109/TEVC.2016.2592479).

Algorithms 2–6 of Jiang and Yang specify layered directions, range scaling, regional strength and round-based survival. The MATLAB variant uses a generic simplex lattice and first-front ranges. Its local fitness loop uses a region index as the domination matrix column for every member of that region. This makes their local raw fitness identical. Here each candidate receives the strengths of its own local dominators. We follow Algorithm 3 for combined-pool scaling and Algorithm 6 for all rounds, including the last generation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/spear.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_spear.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_spear.py) · [Catalogue](index.md)
