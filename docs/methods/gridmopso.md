# MOPSO

**Sample swarm leaders by inverse occupancy of repository cells.** `divisions` sets the grid resolution along each objective. The repository in `best_front` has capacity `pop_size`. Use `GridMOPSO` for the grid formulation. The existing `MOPSO` class retains its uniform leader sampling for compatibility.

## Example

```python
from metamoo import GridMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GridMOPSO(epoch=5, pop_size=24, seed=42, divisions=6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[C. A. Coello Coello and M. S. Lechuga, MOPSO: A proposal for multiple objective particle swarm optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2002, 1051-1056](https://doi.org/10.1109/CEC.2002.1004388).

The 2002 proposal uses an external repository. The [authors’ extended paper](https://doi.org/10.1109/TEVC.2004.826067) details inverse-occupancy roulette. The snapshot passes raw counts to a platform roulette helper outside the method directory. We make the inverse probability explicit, retain its most-crowded-cell deletion and random personal-best tie break, initialize speeds to zero and reverse the affected components on boundary hits. No later mutation schedule is applied.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gridmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gridmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gridmopso.py) · [Catalogue](index.md)
