# MaOEA-DDFC

**Combine directional diversity with favorable convergence.** Mating uses dominance followed by favorable convergence. During survival, `neighbors` specifies the density neighborhood on the simplex and `shortlist` limits the candidates in each inverse-fitness draw.

## Example

Run `python examples/algorithms/exam_maoeaddfc.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MaOEADDFC
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Try shortlist=1 to always fill the sparsest direction. Larger lists give convergence more
    # influence.
    model = MaOEADDFC(epoch=5, pop_size=24, seed=42, neighbors=5, shortlist=3)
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

[J. Cheng, G. G. Yen, and G. Zhang, A many-objective evolutionary algorithm with enhanced mating and environmental selections, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 592-605](https://doi.org/10.1109/TEVC.2015.2424921).

The MATLAB boundary test compares already shifted coordinates to the original ideal. This can divide by zero on translated problems. Python evaluates the equivalent reciprocal sum with an explicit boundary limit. It preserves the inverse-weight lottery and uses a guarded intercept fit for singular fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/maoeaddfc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_maoeaddfc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_maoeaddfc.py) · [Catalogue](index.md)
