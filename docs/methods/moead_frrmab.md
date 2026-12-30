# MOEA-D-FRRMAB

**Select four differential operators by recent fitness-rate rank.** `window` stores operator choices and summed fractional improvements. `decay` reduces credit by rank and `exploration` scales the upper confidence bound. Use at least six individuals and six neighbors. With the default resource allocation, an epoch consists of five subgenerations.

## Example

Run `python examples/algorithms/exam_moead_frrmab.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADFRRMAB, FloatVar, Problem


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

    # Rank operators by the last 16 rewards. Decay discounts operators with lower ranks.
    model = MOEADFRRMAB(epoch=5, pop_size=30, seed=42, window=16, decay=0.9)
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

[K. Li, A. Fialho, S. Kwong, and Q. Zhang, Adaptive operator selection with bandits for a multiobjective evolutionary algorithm based on decomposition, IEEE Transactions on Evolutionary Computation, 2014, 18(1): 114-130](https://colalab.ai/publications/LiFKZ14.pdf).

The four formulas, including the sign of the target term, follow section IV of the paper. MATLAB can include the target among the five donors. Here all donor indices differ from the target and the first two operators always cross at least one coordinate. An untried operator gets priority. A zero reward window uses zero credits and finite exploration scores, avoiding 0/0.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_frrmab.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_frrmab.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_frrmab.py) · [Catalogue](index.md)
