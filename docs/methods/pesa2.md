# PESA-II

**Choose occupied objective cells before choosing parents.** `divisions` sets the number of bins per objective. A tournament between two cells favors the less crowded cell. Each step evaluates `pop_size` children even when the surviving front is smaller.

## Example

Run `python examples/algorithms/exam_pesa2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import PESA2, FloatVar, Problem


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

    # Split each axis into eight bins. Select a cell first, then draw a parent inside it.
    model = PESA2(epoch=5, pop_size=24, seed=42, divisions=8)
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

[D. W. Corne, N. R. Jerram, J. D. Knowles, and M. J. Oates, PESA-II: Region-based selection in evolutionary multiobjective optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2001, 283-290](https://www.researchgate.net/publication/239062948_PESA-II_Region-based_selection_in_evolutionary_multiobjective_optimization).

The paper describes selection on occupied hyperboxes followed by a draw within the chosen box. The MATLAB tournaments and repeated deletion from the fullest boxes implement this idea. We retain its generational update, initial full population and fixed bin count. Flat objectives map to bin zero. MetaMoo also takes constraint violation into account during front extraction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/pesa2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_pesa2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_pesa2.py) · [Catalogue](index.md)
