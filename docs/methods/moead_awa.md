# MOEA-D-AWA

**Move Chebyshev weights toward sparse parts of the external front.** Use `start` as the fraction of the search before adjustment, `period` in subgenerations and `rate` as the fraction of weights to replace. Five resource allocation rounds make one epoch. The example shortens the default 100-round period so adjustments are visible.

## Example

Run `python examples/algorithms/exam_moead_awa.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADAWA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Begin adapting after 40% of the run. Replace up to 10% of directions per adjustment.
    model = MOEADAWA(epoch=5, pop_size=30, seed=42, rate=0.1, start=0.4, period=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[Y. Qi, X. Ma, F. Liu, L. Jiao, J. Sun, and J. Wu, MOEA/D with adaptive weight adjustment, Evolutionary Computation, 2014, 22(2): 231-264](https://doi.org/10.1162/EVCO_a_00109).

The article abstract confirms the geometric initialization and periodic redistribution. The distance-product rule and allocation schedule follow the MATLAB source. That loop retains only the last offspring batch, leaves stale neighbor indices after moving weights and can divide by zero at the ideal. We collect all five batches, rebuild neighborhoods and utility baselines, and floor denominators. Adjustments occur at epoch boundaries, after at least the specified interval.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_awa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_awa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_awa.py) · [Catalogue](index.md)
