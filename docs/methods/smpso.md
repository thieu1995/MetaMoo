# SMPSO

**Constrict particle speeds and limit each component to half its search range.** `mutation_fraction` is the probability of applying bounded polynomial mutation to a particle. The polynomial operator then changes coordinates independently with probability 1/d. Leaders win binary crowding tournaments in the external archive.

## Example

Run `python examples/algorithms/exam_smpso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SMPSO, FloatVar, Problem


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

    # Each particle has a 15% chance of entering polynomial mutation after its speed-limited move.
    model = SMPSO(epoch=5, pop_size=24, seed=42, mutation_fraction=0.15)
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

[A. J. Nebro, J. J. Durillo, J. Garcia-Nieto, C. A. Coello Coello, F. Luna, and E. Alba, SMPSO: A new PSO-based metaheuristic for multi-objective optimization, Proceedings of the IEEE Symposium on Computational Intelligence in Multi-Criteria Decision-Making, 2009, 66-73](https://idus.us.es/bitstream/handle/11441/109002/SMPSO%2C%20A%20new%20PSO-based%20metaheuristic.pdf?sequence=1).

The snapshot implements the paper’s constriction and half-range cap, including 0.001 boundary damping and a 15% mutation gate. We retain its positive constriction magnitude, independent particle gates and preference for a new personal best on incomparable costs. MetaMoo collapses duplicate objective vectors in the repository and considers feasibility.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/smpso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_smpso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_smpso.py) · [Catalogue](index.md)
