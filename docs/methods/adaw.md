# AdaW

**Generate weights from archive points in uncovered niches.** An external archive holds at most twice the population size. Each epoch visits all subproblems. Every five percent of the run, until the last tenth, isolated archive solutions can introduce a new direction. Redundant and then crowded directions are removed to restore the requested size.

## Example

Run `python examples/algorithms/exam_adaw.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import AdaW, FloatVar, Problem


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

    # Each direction compares five neighboring weights. New directions target gaps in the archive.
    model = AdaW(epoch=10, pop_size=24, seed=42, n_neighbors=5)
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

[M. Li and X. Yao, What weights work for you? Adapting weights for any Pareto front shape in decomposition-based evolutionary multiobjective optimisation, Evolutionary Computation, 2020, 28(2): 227-253](https://arxiv.org/abs/1709.02679).

Sections 3.2–3.6 agree with the two niche radii in the snapshot. Its admission test accepts any equality and its mode operation checks only one duplicate group. MetaMoo applies the objective-sum tie break in equation 4 and compares the worst weights across all groups tied for maximum multiplicity as specified after equation 7. A singleton archive has no measurable niche radius and skips adaptation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/adaw.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_adaw.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_adaw.py) · [Catalogue](index.md)
