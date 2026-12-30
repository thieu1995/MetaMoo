# MaOEA-CSS

**Coordinate angular diversity and scalar convergence in both selection stages.** Mating compares achievement scores and the nearest angle. Survival compares distances to the running ideal within the most crowded pair. `threshold` is a nonnegative tolerance in cost units.

## Example

Run `python examples/algorithms/exam_maoeacss.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MaOEACSS
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # A zero threshold favors the closer member of a crowded pair. Raise it to protect diversity
    # when distances are similar.
    model = MaOEACSS(epoch=5, pop_size=24, seed=42, threshold=0.0)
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

[Z. He and G. G. Yen, Many-objective evolutionary algorithms based on coordinated selection strategy, IEEE Transactions on Evolutionary Computation, 2017, 21(2): 220-233](https://doi.org/10.1109/TEVC.2016.2598687).

The supplied code selects the second parent whenever the first fails either criterion. Python breaks trade-offs randomly to remove ordering bias, then applies rank-dependent acceptance. The threshold rule uses lexicographically sorted neighbor angles with clipping for floating-point error. For negative objectives the scalar weights use translated costs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/maoeacss.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_maoeacss.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_maoeacss.py) · [Catalogue](index.md)
