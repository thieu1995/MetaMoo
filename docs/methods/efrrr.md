# EFR-RR

**Restrict ensemble fitness ranking to the closest reference directions.** A solution competes on its `neighbors` most aligned subproblems and keeps its best position among them. Repeated ranks are resolved using seeded random draws. The intercept normalization is updated on each combined population.

## Example

Run `python examples/algorithms/exam_efrrr.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import EFRRR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Set neighbors=1 for a single competition per solution. Larger values let each point compete on
    # several adjacent rays.
    model = EFRRR(epoch=5, pop_size=24, seed=42, neighbors=2)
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

The supplied main loop only computes mating ranks before entering the evolutionary loop. This implementation carries updated restricted ensemble ranks with the survivors, so the next tournament uses the current individuals. Positive floors on axial weights prevent zero denominators.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/efrrr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_efrrr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_efrrr.py) · [Catalogue](index.md)
