# hpaEA

**Identify promising points using local hyperplanes.** When the first front overflows, form a local plane through the immediate predecessor in each objective. Promising survivors participate in the next mating pool. Reference directions and late objective bins promote coverage.

## Example

Run `python examples/algorithms/exam_hpaea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import HpaEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Check model.promising after solve() for indices of the survivors invited to the next mating
    # pool.
    model = HpaEA(epoch=5, pop_size=24, seed=42)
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

[H. Chen, Y. Tian, W. Pedrycz, G. Wu, R. Wang, and L. Wang, Hyperplane assisted evolutionary algorithm for many-objective optimization problems, IEEE Transactions on Cybernetics, 2020, 50(7): 3367-3380](https://doi.org/10.1109/TCYB.2019.2899225).

Chen et al. use local hyperplanes to guide selection. In the supplied routine the determinant check skips negative orientations and two neighbours are excluded by row number. This implementation checks rank, accepts either orientation and limits even an oversized set of preferred solutions to the requested population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/hpaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_hpaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_hpaea.py) · [Catalogue](index.md)
