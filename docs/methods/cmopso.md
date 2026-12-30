# CMOPSO

**Choose a guide for each particle by angular competition between elites.** The first `elite_size` candidates in rank and crowding order compete in pairs. The guide with the smaller angle to the current cost vector attracts the particle. Parent and child velocities travel with the selected solutions.

## Example

```python
from metamoo import CMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = CMOPSO(epoch=5, pop_size=24, seed=42, elite_size=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[X. Zhang, X. Zheng, R. Cheng, J. Qiu, and Y. Jin, A competitive mechanism based multi-objective particle swarm optimizer with fast convergence, Information Sciences, 2018, 427: 63-76](https://www.sciencedirect.com/science/article/pii/S0020025517310344).

The authors describe pairwise learning in the current swarm. The ten-leader cutoff, coordinate-wise acceleration and lexicographic nearest-neighbor deletion come from the MATLAB operators. Its fixed ten indices can overrun small swarms. We cap the pool, define a right angle for zero vectors and use unit scale for flat first-front columns.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmopso.py) · [Catalogue](index.md)
