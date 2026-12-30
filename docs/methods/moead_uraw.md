# MOEA-D-URAW

**Initialize random maximin directions and adapt them by sparsity.** For continuous problems use the default DE and polynomial variation. Select `variation='ga'` for the genetic operator used in the snapshot. The initial design includes the axes and centroid when space permits. `candidates` controls the size of the normalized random pool. The last tenth of epochs keeps the weights fixed.

## Example

Run `python examples/algorithms/exam_moead_uraw.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEADURAW
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Sample 500 candidate directions before choosing weights that are far apart.
    model = MOEADURAW(epoch=5, pop_size=24, seed=42, candidates=500)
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

[L. R. C. Farias and A. F. R. Araujo, Many-objective evolutionary algorithm based on decomposition with random and adaptive weights. In Proceedings of the IEEE International Conference on Systems, Mans and Cybernetics, 2019](https://doi.org/10.1109/SMC.2019.8914005).

The MATLAB citation points to the 2019 follow-up. We checked Algorithm 1 and Tables 1–2 in [Farias et al., GECCO 2018](https://arxiv.org/abs/1908.05383). Those experiments use DE and k = max(2, M − 1), whereas the snapshot uses genetic crossover and M neighbors for sparsity. As in MATLAB, archive truncation removes the most crowded member, resolving an inconsistency with line 25 of the pseudocode. The adaptation interval is at least one and reciprocal weights remain finite at zeros.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_uraw.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_uraw.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_uraw.py) · [Catalogue](index.md)
