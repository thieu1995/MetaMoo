# NNIA

**Clone sparsely surrounded nondominated solutions in proportion to crowding.** `active` limits the number of antibodies used for cloning. `clones` is the nominal clone count. Each positive quota is rounded up separately, so the number of real evaluations per generation may exceed this target. The dominant population can be smaller than `pop_size`.

## Example

Run `python examples/algorithms/exam_nnia.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import NNIA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Clone at most eight active solutions. Rounding can push the count above 24 copies.
    model = NNIA(epoch=5, pop_size=24, seed=42, active=8, clones=24)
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

[M. Gong, L. Jiao, H. Du, and L. Bo, Multiobjective immune algorithm with nondominated neighbor-based selection, Evolutionary Computation, 2008, 16(2): 225-255](https://doi.org/10.1162/evco.2008.16.2.225).

Equation 11 and section 3.1 prescribe ceiling quotas and twice the largest interior crowding distance for boundaries. MATLAB applies this rule, with uniform weights for all-infinite crowding. We include a fallback for zero total distance as well. Each clone mates with a random active antibody, with mutation independent of fitness.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nnia.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nnia.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nnia.py) · [Catalogue](index.md)
