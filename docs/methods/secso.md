# S-ECSO

**Promote sparse decisions before competitions among three sub-swarms.** Use at least three particles. The soft threshold decays from `high` to `low` times each variable range. One loser learns from the winner, the other from local and global guides. Local search also evaluates a one-coordinate perturbation of each distinct elite.

## Example

Run `python examples/algorithms/exam_secso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SECSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=60)

    # Decrease the soft threshold from 35% of each variable range to zero.
    model = SECSO(epoch=5, pop_size=24, seed=42, high=0.35, low=0)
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

[X. Wang, K. Zhang, J. Wang, and Y. Jin, An enhanced competitive swarm optimizer with strongly convex sparse operator for large-scale multi-objective optimization, IEEE Transactions on Evolutionary Computation, 2022, 26(5): 859-871](https://doi.org/10.1109/TEVC.2021.3111209).

The article proposes a strongly convex sparsity step and enhanced competition. We follow the supplied thresholding, rank-based acceptance and three-way grouping. The MATLAB split can leave the second group one particle short when N is divisible by three. We balance the groups and let unpaired particles sit out a round. Repairs honor nonzero lower bounds, evaluation counts include probes and the last competition contributes to the reported archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/secso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_secso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_secso.py) · [Catalogue](index.md)
