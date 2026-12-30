# MOEA-D-AWA

**Move Chebyshev weights toward sparse parts of the external front.** Use `start` as the fraction of the search before adjustment, `period` in subgenerations and `rate` as the fraction of weights to replace. Five resource allocation rounds make one epoch. The example shortens the default 100-round period so adjustments are visible.

## Example

Run `python examples/algorithms/exam_moead_awa.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADAWA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Begin adapting after 40% of the run. Replace up to 10% of directions per adjustment.
    model = MOEADAWA(epoch=5, pop_size=30, seed=42, rate=0.1, start=0.4, period=5)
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

[Y. Qi, X. Ma, F. Liu, L. Jiao, J. Sun, and J. Wu, MOEA/D with adaptive weight adjustment, Evolutionary Computation, 2014, 22(2): 231-264](https://doi.org/10.1162/EVCO_a_00109).

The article abstract confirms the geometric initialization and periodic redistribution. The distance-product rule and allocation schedule follow the MATLAB source. That loop retains only the last offspring batch, leaves stale neighbor indices after moving weights and can divide by zero at the ideal. We collect all five batches, rebuild neighborhoods and utility baselines, and floor denominators. Adjustments occur at epoch boundaries, after at least the specified interval.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_awa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_awa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_awa.py) · [Catalogue](index.md)
