# SLMEA

**Cluster sparse decision masks by activation patterns.** A rolling archive of up to 100 distinct first-front outcomes records their masks. `start` controls when clustered variation begins. Its probability and group count then adapt to the nondominated success of grouped offspring. Binary and real variables must allow zero.

## Example

Run `python examples/algorithms/exam_slmea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SLMEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=40)

    # Inspect model.mask to see which coordinates are active. Set start=2 here to observe grouped
    # search within five epochs.
    model = SLMEA(epoch=5, pop_size=24, seed=42, start=2, groups=6)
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

[Y. Tian, Y. Feng, X. Zhang and C. Sun, A Fast Clustering Based Evolutionary Algorithm for Super-Large-Scale Sparse Multi-Objective Optimization, IEEE/CAA Journal of Automatica Sinica, 2023, 10(4), 1048–1063](https://doi.org/10.1109/JAS.2022.105437).

The supplied implementation separates constant masks and groups mixed coordinates by their Jaccard distance to a balanced column. We follow its CPU path with vectorized reductions, preserving score-to-mask alignment. Zero unions and batches with only one variation type have explicit handling. No GPU runtime is needed.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/slmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_slmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_slmea.py) · [Catalogue](index.md)
