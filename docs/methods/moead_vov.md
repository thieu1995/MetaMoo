# MOEA-D-VOV

**Estimate front coverage with projected virtual objective vectors.** Every `period` epochs for at most `updates` rounds, project nearby normalized archive points onto `rays` directions. `threshold` controls projection acceptance. Greedy farthest-point sampling with p = 0.5 retains representative directions. Virtual points guide weights only and never count as objective evaluations.

## Example

Run `python examples/algorithms/exam_moead_vov.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADVOV, FloatVar, Problem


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

    # Try two coverage updates, two epochs apart, using 256 virtual directions.
    model = MOEADVOV(epoch=5, pop_size=24, seed=42, period=2, updates=2, rays=256)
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

[T. Takagi, K. Takadama, and H. Sato, Weight vector arrangement using virtual objective vectors in decomposition-based MOEA, Proceedings of the IEEE Congress on Evolutionary Computation, 2021, 1462-1469](https://doi.org/10.1109/CEC45853.2021.9504954).

The [CEC 2021 abstract, contribution 326](https://cec2021.mini.pw.edu.pl/upload/CEC-2021/_IEEE-CEC-2021-paper-abstracts.pdf#page=58) supports supplementing front estimates with virtual points. Projection, the half-norm and the 5000-point history follow the supplied code. We use a simplex lattice or a seeded simplex sample for large pools in place of ILD. The implementation processes projections in blocks and updates nearest distances incrementally. If too few distinct points exist, previous directions complete the design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_vov.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_vov.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_vov.py) · [Catalogue](index.md)
