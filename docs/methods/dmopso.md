# dMOPSO

**Decompose by PBI and restart stagnant particles using Gaussian samples.** Each personal memory optimizes one direction. `max_age` counts unsuccessful steps before a restart. `leaders` stores the full set of representatives. `best_front` exposes its nondominated subset.

## Example

Run `python examples/algorithms/exam_dmopso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import DMOPSO, FloatVar, Problem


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

    # Restart particles after two consecutive steps without a personal improvement.
    model = DMOPSO(epoch=5, pop_size=24, seed=42, max_age=2)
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

[S. Z. Martinez and C. A. Coello Coello, A multi-objective particle swarm optimizer based on decomposition, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2011, 69-76](https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p69.pdf).

Equation 5 of the GECCO paper really does center the normal distribution on half the difference of the two positions. We keep this unusual convention. MATLAB omits the shuffle in step 2 and leaves stale personal memory at restarts. We shuffle guides and clear velocity, age and memory on restart. Like the snapshot, we update the ideal point in batches, and allocate each candidate index to at most one direction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/dmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_dmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_dmopso.py) · [Catalogue](index.md)
