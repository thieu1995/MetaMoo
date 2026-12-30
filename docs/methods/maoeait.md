# MaOEA-IT

**Learn a decision subspace before optimizing reference lines independently.** `epoch` controls weighted convergence search. `line_steps` controls each subsequent axis and reference search. With population N and M objectives the second stage uses N × (M + N) × (1 + line_steps) evaluations. Choose a small population for exploratory runs.

## Example

Run `python examples/algorithms/exam_maoeait.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MaOEAIT
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use 12 directions and one step per line to limit the quadratic cost. Retain enough principal
    # components for 99% of the sample variance.
    model = MaOEAIT(epoch=5, pop_size=12, seed=42, line_steps=1, variance=0.99)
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

[Y. Sun, B. Xue, M. Zhang, G. G. Yen, A new two-stage evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(5): 748-761](https://doi.org/10.1109/TEVC.2018.2882166).

Sun et al. separate convergence and diversity. The supplied subspace routine keeps the first variables by index after counting singular values. This implementation projects trials onto the learned principal directions, centers each variable, clips to its bounds and recomputes the moving scalarization for both parents and children. The per-line budgets are explicit. Use real-valued decision variables.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/maoeait.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_maoeait.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_maoeait.py) · [Catalogue](index.md)
