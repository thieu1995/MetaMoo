# CMOPSO

**Choose a guide for each particle by angular competition between elites.** The first `elite_size` candidates in rank and crowding order compete in pairs. The guide with the smaller angle to the current cost vector attracts the particle. Parent and child velocities travel with the selected solutions.

## Example

Run `python examples/algorithms/exam_cmopso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # For each particle, two of the eight elites compete to supply its movement direction.
    model = CMOPSO(epoch=5, pop_size=24, seed=42, elite_size=8)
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

[X. Zhang, X. Zheng, R. Cheng, J. Qiu, and Y. Jin, A competitive mechanism based multi-objective particle swarm optimizer with fast convergence, Information Sciences, 2018, 427: 63-76](https://www.sciencedirect.com/science/article/pii/S0020025517310344).

The authors describe pairwise learning in the current swarm. The ten-leader cutoff, coordinate-wise acceleration and lexicographic nearest-neighbor deletion come from the MATLAB operators. Its fixed ten indices can overrun small swarms. We cap the pool, define a right angle for zero vectors and use unit scale for flat first-front columns.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmopso.py) · [Catalogue](index.md)
