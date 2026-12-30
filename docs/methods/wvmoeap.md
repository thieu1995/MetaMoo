# WV-MOEA-P

**Search several preferred directions with stable matching.** Supply a vector or one nonnegative row of weights per preferred direction in `points`. `width` controls the spread of each local design. Reserve at least two individuals per group.

## Example

Run `python examples/algorithms/exam_wvmoeap.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import WVMOEAP, FloatVar, Problem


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

    # Each row assigns weights in objective order. Swap the entries to target the opposite part of
    # the trade-off.
    model = WVMOEAP(epoch=5, pop_size=24, seed=42, points=[[0.8, 0.2], [0.2, 0.8]], width=0.05)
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

[X. Zhang, X. Jiang, and L. Zhang, A weight vector based multi-objective optimization algorithm with preference, Acta Electronica Sinica (Chinese), 2016, 44(11): 2639-2645](https://doi.org/10.3969/j.issn.0372-2112.2016.11.011).

The abstract specifies preference-guided decomposition. For the affine transformation, differential variation and stable matching we follow the supplied implementation. It indexes the neighbourhood by local row even for later groups. Here each group has its own local simplex and parent pool, with two neighbours available for small examples.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/wvmoeap.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_wvmoeap.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_wvmoeap.py) · [Catalogue](index.md)
