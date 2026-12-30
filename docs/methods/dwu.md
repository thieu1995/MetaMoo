# DWU

**Spread solutions in decision space using dominance weights.** The distance between two designs is divided by one plus the gap between their dominance weights. Choose comparable units for decision variables because the Euclidean distances use the encoded scale.

## Example

Run `python examples/algorithms/exam_dwu.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import DWU, FloatVar, Problem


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

    # Inspect agent.solution for each design. Two distinct designs may have very similar objective
    # values.
    model = DWU(epoch=5, pop_size=24, seed=42)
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

[G. Moreira and L. Paquete, Guiding under uniformity measure in the decision space, Proceedings of the IEEE Latin American Conference on Computational Intelligence, 2019](https://doi.org/10.1109/LACCI47412.2019.9037034).

The proceedings citation identifies the decision-space uniformity method. The exact weighting and initial pair here follow the supplied routine. Its nearest-neighbour search includes unfilled zero rows in the selected matrix. We restrict distances to actual survivors and mask the diagonal when choosing the first pair.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/dwu.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_dwu.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_dwu.py) · [Catalogue](index.md)
