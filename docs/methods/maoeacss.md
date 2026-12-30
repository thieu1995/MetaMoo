# MaOEA-CSS

**Coordinate angular diversity and scalar convergence in both selection stages.** Mating compares achievement scores and the nearest angle. Survival compares distances to the running ideal within the most crowded pair. `threshold` is a nonnegative tolerance in cost units.

## Example

Run `python examples/algorithms/exam_maoeacss.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MaOEACSS, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # A zero threshold favors the closer member of a crowded pair. Raise it to protect diversity
    # when distances are similar.
    model = MaOEACSS(epoch=5, pop_size=24, seed=42, threshold=0.0)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Minimize the longest walk among the nondominated locations found.
    site = min(front, key=lambda a: max(a.objectives))
    print("Pickup coordinates", site.solution.round(3))
    print("Walking distances by district", site.objectives.round(3))
```

## Reference and implementation review

[Z. He and G. G. Yen, Many-objective evolutionary algorithms based on coordinated selection strategy, IEEE Transactions on Evolutionary Computation, 2017, 21(2): 220-233](https://doi.org/10.1109/TEVC.2016.2598687).

The supplied code selects the second parent whenever the first fails either criterion. Python breaks trade-offs randomly to remove ordering bias, then applies rank-dependent acceptance. The threshold rule uses lexicographically sorted neighbor angles with clipping for floating-point error. For negative objectives the scalar weights use translated costs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/maoeacss.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_maoeacss.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_maoeacss.py) · [Catalogue](index.md)
