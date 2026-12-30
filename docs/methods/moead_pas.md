# MOEA-D-PaS

**Choose an Lp scalarization separately for each direction.** The exponent starts at one. At the end of each sweep, the probability of reconsidering it decreases linearly towards zero. The candidate exponents in `powers` may include infinity for the Chebyshev limit. `model.p` stores the current choice for each direction.

## Example

Run `python examples/algorithms/exam_moead_pas.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MOEADPaS, Problem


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

    # Choose a separate exponent for each weight. Infinity includes the Chebyshev option.
    model = MOEADPaS(epoch=5, pop_size=24, seed=42, powers=(1, 2, 4, 8, float("inf")))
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

[R. Wang, Q. Zhang, and T. Zhang, Decomposition-based algorithms using Pareto adaptive scalarizing methods, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 821-837](https://doi.org/10.1109/TEVC.2016.2521175).

The authors’ abstract confirms adaptation across the Lp family. Exponent trials, perpendicular-distance selection and the decreasing schedule are based on the MATLAB source. That loop holds the ideal fixed over an entire sweep, so better children can give negative bases and invalid odd roots. We update the ideal before comparison, use scaled absolute norms and give flat objectives a unit denominator.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_pas.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_pas.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_pas.py) · [Catalogue](index.md)
