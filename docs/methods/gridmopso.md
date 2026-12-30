# MOPSO

**Sample swarm leaders by inverse occupancy of repository cells.** `divisions` sets the grid resolution along each objective. The repository in `best_front` has capacity `pop_size`. Use `GridMOPSO` for the grid formulation. The existing `MOPSO` class retains its uniform leader sampling for compatibility.

## Example

Run `python examples/algorithms/exam_gridmopso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import GridMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use six bins per objective. A leader is more likely to come from a lightly occupied cell.
    model = GridMOPSO(epoch=5, pop_size=24, seed=42, divisions=6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[C. A. Coello Coello and M. S. Lechuga, MOPSO: A proposal for multiple objective particle swarm optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2002, 1051-1056](https://doi.org/10.1109/CEC.2002.1004388).

The 2002 proposal uses an external repository. The [authors’ extended paper](https://doi.org/10.1109/TEVC.2004.826067) details inverse-occupancy roulette. The snapshot passes raw counts to a platform roulette helper outside the method directory. We make the inverse probability explicit, retain its most-crowded-cell deletion and random personal-best tie break, initialize speeds to zero and reverse the affected components on boundary hits. No later mutation schedule is applied.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gridmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gridmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gridmopso.py) · [Catalogue](index.md)
