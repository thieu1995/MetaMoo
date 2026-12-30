# MOPSO-CD

**Use opposite tails of the crowding distribution for guidance and deletion.** `tail` controls the fraction eligible at either end. `mutation_fraction` sets the early portion of the run with decreasing single-coordinate perturbations. Set it to zero to disable mutation.

## Example

Run `python examples/algorithms/exam_mopsocd.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOPSOCD, FloatVar, Problem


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

    # Leaders come from the least crowded 15%. Deletion samples the most crowded 15%.
    model = MOPSOCD(epoch=5, pop_size=24, seed=42, tail=0.15)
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

[C. R. Raquel and P. C. Naval Jr, An effective use of crowding distance in multiobjective particle swarm optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2005, 257-264](https://gpbib.cs.ucl.ac.uk/gecco2005/docs/p257.pdf).

Section 2 uses top and bottom portions of the crowding order, fixed inertia 0.4 and unit acceleration coefficients. The MATLAB archive matches both tails but uses random acceleration, random inertia and polynomial mutation. The defaults here use the paper’s motion and a shrinking MOPSO mutation window. We follow MATLAB for batch archive updates, recomputing crowding after each removal, and replace personal bests only on strict improvement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mopsocd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mopsocd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mopsocd.py) · [Catalogue](index.md)
