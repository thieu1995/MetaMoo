# CA-MOEA

**Fit reference points to irregular fronts with Ward clustering.** Complete fronts survive first. CA-MOEA uses normalized extrema and cluster means to choose from the last front. Each occupied reference receives a representative before secondary sampling.

## Example

Run `python examples/algorithms/exam_camoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import CAMOEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use enough individuals to leave room for both axis extremes and cluster centers. The cluster
    # count adjusts to the remaining slots.
    model = CAMOEA(epoch=5, pop_size=24, seed=42)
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

[Y. Hua, Y. Jin, K. Hao, A clustering-based adaptive evolutionary algorithm for multiobjective optimization with irregular Pareto fronts, IEEE Transactions on Cybernetics, 2019, 49(7): 2758-2770](https://doi.org/10.1109/TCYB.2018.2834466).

The reference generation and distance-based selection reflect the paper's adaptive clustering design. The MATLAB loop assumes that a maximum cluster count always yields that count. SciPy's Ward tree is cut by count and means are taken only for occupied groups. Flat objectives normalize to zero. Secondary sampling uses the supplied group-size threshold of three.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/camoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_camoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_camoea.py) · [Catalogue](index.md)
