# MOEA-D-DYTS

**Choose reproduction operators with dynamic Thompson sampling.** Four DE formulas and one uniform perturbation compete for each evaluation. `cap` bounds the sum of the two Beta parameters per operator, discounting old evidence. Inspect `posterior` and `uses` after solving. Population and neighborhood sizes must be at least six.

## Example

Run `python examples/algorithms/exam_moead_dyts.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDYTS, FloatVar, Problem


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

    # A cap of 12 limits how long older operator successes affect Thompson sampling.
    model = MOEADDYTS(epoch=5, pop_size=30, seed=42, cap=12)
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

[L. Sun and K. Li, Adaptive operator selection based on dynamic Thompson sampling for MOEA/D, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2020, 271-284](https://arxiv.org/abs/2004.10874).

Section 3.3 confirms the one-sided uniform move. The MATLAB reward counts every replacement, including ties. Equation 10 in section 3.4 requires strictly positive fitness improvement. The Python policy checks this before capped replacements, uses the same ideal for both scores and updates only the sampled operator.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_dyts.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_dyts.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_dyts.py) · [Catalogue](index.md)
