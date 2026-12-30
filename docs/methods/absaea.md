# AB-SAEA

**Switch from angle-only selection to angle-penalized surrogate infill.** The adaptive acquisition score blends scaled predictive means and variances. `initial` controls the Latin design. `inner` counts predicted generations and `mu` caps the number of true observations per epoch. Use continuous, box-bounded problems.

## Example

Run `python examples/algorithms/exam_absaea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import ABSAEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=3)

    # The predictor ranks the trials. At most three distinct designs reach the real objectives per
    # epoch.
    model = ABSAEA(epoch=4, pop_size=16, seed=42, mu=3, inner=6, initial=20)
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

[X. Wang, Y. Jin, S. Schmitt and M. Olhofer, An adaptive Bayesian approach to surrogate-assisted evolutionary multi-objective optimization, Information Sciences 519 (2020), 317–331](https://doi.org/10.1016/j.ins.2020.01.048).

The paper describes an adaptive acquisition function and an angle-to-APD switch. We use the snapshot’s cosine schedule and additive variance term, with range scaling for signed objectives. Its training subsampling draws both parts from the elite prefix. We sample the second part without replacement from the remaining observations. We also honor mu in place of the hard-coded five and exclude previously evaluated designs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/absaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_absaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_absaea.py) · [Catalogue](index.md)
