# MPSO-D

**Combine swarm and differential moves within decomposed objective regions.** MPSO/D starts with twice the requested population. Each direction keeps a regionally nondominated particle or evaluates a new random particle when empty. Use `nfe_counter` to include these extra evaluations.

## Example

Run `python examples/algorithms/exam_mpsod.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MPSOD
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem()

    # Empty angular regions trigger extra evaluations, so compare runs using nfe_counter.
    model = MPSOD(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
```

## Reference and implementation review

[C. Dai, Y. Wang, and M. Ye, A new multi-objective particle swarm optimization algorithm based on decomposition, Information Sciences, 2015, 325: 541-557](https://doi.org/10.1016/j.ins.2015.07.018).

The article describes partitioning objective space and keeping representatives for diversity. The projection divided by the 1.2 power of distance, 90% neighborhood selection and equal PSO/DE split follow the MATLAB implementation. The original ratio is undefined at the ideal point. Here an ideal point wins its region. We include random replacements in the ideal point history and schedule inertia by epoch.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mpsod.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mpsod.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mpsod.py) · [Catalogue](index.md)
