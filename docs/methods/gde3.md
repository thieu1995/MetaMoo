# GDE3

**Pairwise weak dominance with iterative crowding truncation.** Use at least four candidates, `scale` in (0, 2] and `cr` in [0, 1]. Each update evaluates one DE/rand/1/bin trial per target. Feasibility takes priority. Two infeasible candidates compete on their vectors of positive residuals. An infeasible trial has to weakly dominate its parent to replace it. A feasible incomparable pair can temporarily enlarge the population.

## Example

Run `python examples/algorithms/exam_gde3.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import GDE3, FloatVar, Problem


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

    # Scale the donor difference by 0.5 and use a crossover rate of 0.5 for the trial vector.
    model = GDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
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

[S. Kukkonen and J. Lampinen, GDE3: The third evolution step of generalized differential evolution, Proceedings of the IEEE Congress on Evolutionary Computation, 2005, 443-450](https://www.egr.msu.edu/~kdeb/papers/k2005013.pdf).

The trial comparison in Section 3 gives priority to the trial on objective equality. The MATLAB code follows this rule and recomputes crowding after each deletion. Its shared variation operator instead uses the target as base with replacement and an extra polynomial mutation. We retain the paper's three distinct donors and forced crossover coordinate, and ignore negative slack when ranking violations. This corrects the 0.2.0 treatment of equal trials and one-shot truncation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/gde3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_gde3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_gde3.py) · [Catalogue](index.md)
