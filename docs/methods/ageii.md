# AGE-II

**Minimize the worst additive approximation errors to an epsilon archive.** `epsilon` is the grid width in objective units. Set it to zero for exact archive coordinates. `targets` holds the nondominated grid corners used in reduction. `best_front` contains evaluated solutions from the survivor population. This is Wagner and Neumann’s AGE-II.

## Example

Run `python examples/algorithms/exam_ageii.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import AGEII, FloatVar, Problem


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

    # Each archive cell is 0.1 objective units wide. Smaller cells retain finer distinctions.
    model = AGEII(epoch=5, pop_size=24, seed=42, epsilon=0.1)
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

[M. Wagner and F. Neumann, A fast approximation-guided evolutionary multi-objective algorithm, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2013, 687-694](https://cs.adelaide.edu.au/~markus/pub/2013gecco-age2.pdf).

Algorithms 1–3 increment the archive by one grid cell. MATLAB ranks floor-scaled coordinates but then tests the original objectives plus one and keeps multiple representatives per cell. We use one lower corner per cell and shift by epsilon in objective units. Mating retains rank i with probability 1/i, then compares crowding as in section 3.2. The approximation score assumes an unconstrained problem.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ageii.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ageii.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ageii.py) · [Catalogue](index.md)
