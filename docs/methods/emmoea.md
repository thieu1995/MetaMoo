# EMMOEA

**Select expensive evaluations by expected indicator improvement.** `inner` generations search on predicted objectives. A second Gaussian model scores the balance between distance to the ideal and distance to the nearest neighbour. Only the best new candidate is evaluated per epoch.

## Example

Run `python examples/algorithms/exam_emmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import EMMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Set initial to the number of affordable training evaluations. Five epochs use five additional
    # calls.
    model = EMMOEA(epoch=5, pop_size=24, seed=42, initial=16, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[S. Qin, C. Sun, Q. Liu, and Y. Jin, A performance indicator-based infill criterion for expensive multi-/many-objective optimization, IEEE Transactions on Evolutionary Computation, 2023, 27(4): 1085-1099](https://doi.org/10.1109/TEVC.2023.3237605).

Qin et al. propose expected improvement of a performance indicator. The supplied implementation can repeatedly nominate an existing point, and identical outcomes leave the spacing term infinite. We filter known sites before infill, set missing spacing to zero and use the deterministic improvement limit at zero predictive variance.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/emmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_emmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_emmoea.py) · [Catalogue](index.md)
