# MOEA-D-MRDL

**Gate neighborhood replacements by maximum relative diversity loss.** Each batch supplies convergence directions from successful replacements. `gamma` limits the largest ratio of old to new perpendicular distance across all stored directions. A log-linear trend on moving means of length `window` adjusts SBX and Gaussian exploration. Use continuous decision variables.

## Example

Run `python examples/algorithms/exam_moead_mrdl.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADMRDL, FloatVar, Problem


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

    # The four-step window stores successful directions for the diversity-loss test.
    model = MOEADMRDL(epoch=5, pop_size=24, seed=42, gamma=20, window=4)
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

[S. B. Gee, K. C. Tan, V. A. Shim, and N. R. Pal, Online diversity assessment in evolutionary multiobjective optimization: A geometrical perspective, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 542-559](https://doi.org/10.1109/TEVC.2014.2353672).

The publication abstract confirms online geometric diversity assessment in MOEA/D. Projection ratios, the all-neighbors gate and the predictor follow the MATLAB helpers. An empty first generation leaves the predictor idle. A zero-to-zero projection has ratio one and a collapse from positive distance to zero is rejected. A single observation gives a constant forecast. These choices avoid undefined cosine, mean and least-squares calculations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_mrdl.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_mrdl.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_mrdl.py) · [Catalogue](index.md)
