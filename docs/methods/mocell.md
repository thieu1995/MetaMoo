# MOCell

**Mate inside toroidal neighborhoods and feed archive solutions back to cells.** This is synchronous MOCell. All children see the same parent grid. `feedback` sets the maximum number of cells replaced by archive members per generation. Square populations of at least nine give the usual nine-cell neighborhoods. Other sizes use the closest rectangular factorization, with a ring for primes.

## Example

Run `python examples/algorithms/exam_mocell.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MOCell, Problem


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

    # Arrange the 25 cells on a 5 by 5 grid. Feed back at most four archive members per update.
    model = MOCell(epoch=5, pop_size=25, seed=42, feedback=4)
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

[A. J. Nebro, J. J. Durillo, F. Luna, B. Dorronsoro, and E. Alba, MOCell: A cellular genetic algorithm for multiobjective optimization, International Journal of Intelligent Systems, 2009, 24(7): 726-746](https://doi.org/10.1002/int.20358).

The cellular method uses neighborhood competition and archive feedback. MATLAB silently rounds the population down to a square and accepts any child with an improvement in one objective when violations tie. Here we preserve the requested size and use local crowding to resolve incomparable parent and child pairs. The archive also includes initial nondominated solutions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mocell.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mocell.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mocell.py) · [Catalogue](index.md)
