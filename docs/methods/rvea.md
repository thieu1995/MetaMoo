# RVEA

**Select one representative per occupied reference vector by angle-penalized distance.** `alpha` shapes the increasing angular penalty. `fr` sets the fraction of epochs between vector rescalings. Supply `ref_dirs` for an explicit design. Survivor counts may vary with direction coverage, while each epoch still evaluates `pop_size` children. Within a region, feasible candidates take precedence.

## Example

Run `python examples/algorithms/exam_rvea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Alpha controls the growth of the angle penalty. Adapt directions every 20% of the run.
    model = RVEA(epoch=10, pop_size=28, seed=42, alpha=2, fr=0.2)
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

[R. Cheng, Y. Jin, M. Olhofer, and B. Sendhoff, A reference vector guided evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 773-791](https://doi.org/10.1109/TEVC.2016.2519378).

We checked the translated objectives, angular penalty, and periodic range adaptation against the authors’ environmental selection and adaptation procedures. MATLAB may produce zero vectors for constant columns. We preserve the corresponding original scale, clamp angular roundoff and allow a one-member population to regenerate by mutation. MetaMoo uses an exact-size simplex design by default.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rvea.py) · [Catalogue](index.md)
