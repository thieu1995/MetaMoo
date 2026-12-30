# one-by-one EA

**Select one point at a time and defer neighbors and dominated points.** The first pass favors points near coordinate axes and then the ideal. Remaining passes reconsider deferred neighbors and dominated points in that order. `zeta` is the initial cosine-distance threshold. First-pass occupancy controls the next threshold. Mating compares selection rank and local isolation.

## Example

Run `python examples/algorithms/exam_onebyoneea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import OneByOneEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Zeta initializes the control of how aggressively the solver defers nearby solutions.
    model = OneByOneEA(epoch=5, pop_size=24, seed=42, zeta=1.0)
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

[Y. Liu, D. Gong, J. Sun, and Y. Jin, A many-objective evolutionary algorithm using a one-by-one selection strategy, IEEE Transactions on Cybernetics, 2017, 47(9): 2689-2702](https://yiping0liu.github.io/pdf/1by1EA.pdf).

The authors describe de-emphasizing angular neighbors after each selection. We use the MATLAB cosine-distance convention (one minus similarity), order of deferrals and exponential adjustment. Zero vectors have finite distances. For small populations we use at least one neighbor in mating, where the snapshot can sum an empty slice.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/onebyoneea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_onebyoneea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_onebyoneea.py) · [Catalogue](index.md)
