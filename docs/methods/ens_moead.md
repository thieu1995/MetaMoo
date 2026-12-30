# ENS-MOEA-D

**Learn a distribution over MOEA/D neighborhood sizes.** Each subproblem draws a size for the epoch. Five allocation rounds count one success per offspring that replaced at least one incumbent. `learning_period` specifies how many epochs inform the next draw. The default pool is 25, 50, 75 and 100, scaled down for populations below 100.

## Example

Run `python examples/algorithms/exam_ens_moead.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ENSMOEAD, FloatVar, Problem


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

    # The solver learns which of three neighborhood sizes yields successful replacements.
    model = ENSMOEAD(epoch=5, pop_size=24, seed=42, sizes=(3, 6, 12), learning_period=3)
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

[S. Zhao, P. N. Suganthan and Q. Zhang, Decomposition-Based Multiobjective Evolutionary Algorithm With an Ensemble of Neighborhood Sizes, IEEE Transactions on Evolutionary Computation 16(3), 2012, 442–446](https://doi.org/10.1109/TEVC.2011.2166159).

The article metadata and the [CEC tutorial, slides 113–115](https://cec2017.org/files/tutorials/DEET.pdf#page=113) support per-subproblem sampling and success probabilities. MATLAB resets counts at block boundaries and can divide by zero for unused sizes. MetaMoo uses a rolling learning window, uniform fallback if no size succeeded, and a small probability floor. Explicit sizes must fit the population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ens_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ens_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ens_moead.py) · [Catalogue](index.md)
