# RVEA-iGNG

**Adapt reference vectors by learning the occupied front geometry.** `alpha` controls how quickly the angular penalty increases. `interval` sets the number of training samples between graph insertions. A bounded set of unique nondominated observations supplies training data. Selection can return fewer than `pop_size` designs when directions are empty.

## Example

Run `python examples/algorithms/exam_rveaigng.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import RVEAiGNG
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # A smaller insertion interval lets this short run add nodes. Inspect model.vectors to see which
    # directions were learned.
    model = RVEAiGNG(epoch=5, pop_size=24, seed=42, interval=8, alpha=2)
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

[Q. Liu, Y. Jin, M. Heiderich, T. Rodemann, and G. Yu, An adaptive reference vector-guided evolutionary algorithm using growing neural gas for many-objective optimization of irregular problems, IEEE Transactions on Cybernetics, 2022, 52(5): 2698-2711](https://doi.org/10.1109/TCYB.2020.3020630).

The algorithm of Liu et al. initializes on occupied directions and extrapolates boundary nodes of a growing graph. We track inactivity by samples since the last nearest-pair match, replacing the source's unchanged aggregate edge age. A final freeze augments the directions with archive rays. Overflow is trimmed by extremes and maximin distance.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rveaigng.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rveaigng.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rveaigng.py) · [Catalogue](index.md)
