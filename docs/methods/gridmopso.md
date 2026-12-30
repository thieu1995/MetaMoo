# MOPSO

**Sample swarm leaders by inverse occupancy of repository cells.** `divisions` sets the grid resolution along each objective. The repository in `best_front` has capacity `pop_size`. Use `GridMOPSO` for the grid formulation. The existing `MOPSO` class retains its uniform leader sampling for compatibility.

## Example

Run `python examples/algorithms/exam_gridmopso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, GridMOPSO, Problem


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

    # Use six bins per objective. A leader is more likely to come from a lightly occupied cell.
    model = GridMOPSO(epoch=5, pop_size=24, seed=42, divisions=6)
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

[C. A. Coello Coello and M. S. Lechuga, MOPSO: A proposal for multiple objective particle swarm optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2002, 1051-1056](https://doi.org/10.1109/CEC.2002.1004388).

The 2002 proposal uses an external repository. The [authors’ extended paper](https://doi.org/10.1109/TEVC.2004.826067) details inverse-occupancy roulette. The snapshot passes raw counts to a platform roulette helper outside the method directory. We make the inverse probability explicit, retain its most-crowded-cell deletion and random personal-best tie break, initialize speeds to zero and reverse the affected components on boundary hits. No later mutation schedule is applied.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/gridmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_gridmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_gridmopso.py) · [Catalogue](index.md)
