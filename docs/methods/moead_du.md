# MOEA-D-DU

**Distance-based replacement of a single neighboring subproblem.** The focal parent mates locally with probability `delta=0.9` or globally otherwise. The trial's normalized costs determine its `k` closest weight lines (default 5, capped at N). The nearest improving incumbent under inverse Tchebycheff is replaced. Distances are measured after translation by the ideal and scaling by fitted axis intercepts. Each generation costs N evaluations.

## Example

Run `python examples/algorithms/exam_moead_du.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEADDU
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Each trial considers its four closest weight lines and replaces at most one incumbent.
    model = MOEADDU(epoch=5, pop_size=24, seed=42, k=4, delta=0.9)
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

[Y. Yuan, H. Xu, B. Wang, B. Zhang, and X. Yao, Balancing convergence and diversity in decomposition-based many-objective optimizers, IEEE Transactions on Evolutionary Computation, 2016, 20(2): 180-198](https://doi.org/10.1109/TEVC.2015.2443001).

The paper identifies distance-based allocation of the replacement neighborhood. The MATLAB program ranks by cosine of raw objectives while scoring with normalized coordinates. This can change the replacement under a change of units. We rank by perpendicular distance in the same normalized space as fitness. We keep the snapshot's first-improvement limit, estimate the scale once per sweep, and update the running ideal after each evaluation. The detailed numerical choices are adaptations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_du.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_du.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_du.py) · [Catalogue](index.md)
