# AR-MOEA

**Adapt reference rays with an archive and enhanced inverted generational distance.** AR-MOEA retains directions that cover feasible trade-offs and fills gaps with angularly separated archive members. Inspect `references` for the current rays and `samples` for their supporting cost vectors.

## Example

Run `python examples/algorithms/exam_armoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ARMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # Set pop_size to control the initial number of rays. AR-MOEA adapts these to the feasible front
    # at every generation.
    model = ARMOEA(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, R. Cheng, X. Zhang, and Y. Jin, An indicator-based multiobjective evolutionary algorithm with reference point adaptation for better versatility, IEEE Transactions on Evolutionary Computation, 2018, 22(4): 609-622](https://doi.org/10.1109/TEVC.2017.2749619).

The supplied algorithm uses projected distances and recomputes the enhanced IGD effect after each deletion. Its mating loop subtracts the runner-up distance where the environmental loop adds it. Both Python phases use the actual indicator after removal, including the change in the set of noncontributors. A missing feasible archive falls back to violation tournaments. Constant coordinates use unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/armoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_armoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_armoea.py) · [Catalogue](index.md)
