# PB-NSGA-III

**Use a Pareto front of convergence and novelty to select expensive evaluations.** `initial` is the Latin sample count, defaulting to `pop_size`. Each epoch runs `inner` NSGA-III iterations on Kriging predictions, then evaluates only new candidates selected by the bi-indicator rule. Batch sizes vary. Use continuous, box-bounded problems.

## Example

Run `python examples/algorithms/exam_pbnsga3.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import PBNSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Fit on 24 observations, then run four predicted NSGA-III updates before selecting new designs.
    model = PBNSGA3(epoch=3, pop_size=16, seed=42, initial=24, inner=4)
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

[Z. Song, H. Wang, and H. Xu, A framework for expensive many-objective optimization with Pareto-based bi-indicator infill sampling criterion. Memetic Computing, 2022, 14: 179-191](https://doi.org/10.1007/s12293-021-00351-8).

The paper presents a generic bi-indicator framework and studies a reference-vector instantiation. The snapshot instantiates it with NSGA-III. Both indicator distances are measured after joint normalization. We reuse MetaMoo’s Kriging, intercept normalization and niche selector, exclude previously evaluated designs before the indicator sort and sample one replacement if none remain. Only true evaluations reach the public archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pbnsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pbnsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pbnsga3.py) · [Catalogue](index.md)
