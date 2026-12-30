# CMOPSO

**Choose a guide for each particle by angular competition between elites.** The first `elite_size` candidates in rank and crowding order compete in pairs. The guide with the smaller angle to the current cost vector attracts the particle. Parent and child velocities travel with the selected solutions.

## Example

Run `python examples/algorithms/exam_cmopso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CMOPSO, FloatVar, Problem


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

    # For each particle, two of the eight elites compete to supply its movement direction.
    model = CMOPSO(epoch=5, pop_size=24, seed=42, elite_size=8)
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

[X. Zhang, X. Zheng, R. Cheng, J. Qiu, and Y. Jin, A competitive mechanism based multi-objective particle swarm optimizer with fast convergence, Information Sciences, 2018, 427: 63-76](https://www.sciencedirect.com/science/article/pii/S0020025517310344).

The authors describe pairwise learning in the current swarm. The ten-leader cutoff, coordinate-wise acceleration and lexicographic nearest-neighbor deletion come from the MATLAB operators. Its fixed ten indices can overrun small swarms. We cap the pool, define a right angle for zero vectors and use unit scale for flat first-front columns.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/cmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_cmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_cmopso.py) · [Catalogue](index.md)
