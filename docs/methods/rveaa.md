# RVEAa

**Regenerate empty reference directions to explore irregular fronts.** The first N vectors follow RVEA’s scale adaptation. A second set of N unit vectors explores the front and changes after each generation. The working population can exceed N. Angular truncation limits final output to N, with N evaluations per epoch.

## Example

Run `python examples/algorithms/exam_rveaa.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RVEAa
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Adapt every 20% of the run and regenerate unused directions to explore new regions.
    model = RVEAa(epoch=8, pop_size=24, seed=42, fr=0.2)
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

Section VI and Algorithm 4 describe preserving occupied exploratory vectors and regenerating empty ones in the translated objective range. We retain MATLAB’s angular truncation and filter by constrained dominance to avoid losing feasible points to infeasible dominators. We normalize regenerated vectors and use positive fallback spans when objectives collapse.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rveaa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rveaa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rveaa.py) · [Catalogue](index.md)
