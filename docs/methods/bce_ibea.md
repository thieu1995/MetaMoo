# BCE-IBEA

**Pareto niche exploration coupled to epsilon-IBEA.** The Pareto population (`model.archive`) keeps up to N non-dominated points. The indicator population (`model.pop`) uses `kappa` from IBEA. At most one nearby indicator member triggers an exploratory child. The indicator population selects again before its regular N offspring. An update therefore costs between N and 2N evaluations. Use `best_front` to read the Pareto population.

## Example

Run `python examples/algorithms/exam_bce_ibea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import BCEIBEA, FloatVar, Problem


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

    # The Pareto population explores gaps while kappa scales the indicator-based selection pressure.
    model = BCEIBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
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

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://scispace.com/pdf/pareto-or-non-pareto-bi-criterion-evolution-in-5c150g1fb0.pdf).

The MATLAB code implements the variable-radius exploration of Algorithm 2 and product-based removal from dense niches. We retain the pre-truncation non-dominated count in the radius multiplier. For fewer than four members its index can select the infinite self-distance. We use the furthest available neighbor when there are fewer than three and zero radius for a singleton. The non-Pareto component uses the [corrected IBEA scale](ibea.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/bce_ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_bce_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_bce_ibea.py) · [Catalogue](index.md)
