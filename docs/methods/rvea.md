# RVEA

**Select one representative per occupied reference vector by angle-penalized distance.** `alpha` shapes the increasing angular penalty. `fr` sets the fraction of epochs between vector rescalings. Supply `ref_dirs` for an explicit design. Survivor counts may vary with direction coverage, while each epoch still evaluates `pop_size` children. Within a region, feasible candidates take precedence.

## Example

Run `python examples/algorithms/exam_rvea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RVEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # Alpha controls the growth of the angle penalty. Adapt directions every 20% of the run.
    model = RVEA(epoch=10, pop_size=28, seed=42, alpha=2, fr=0.2)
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

[R. Cheng, Y. Jin, M. Olhofer, and B. Sendhoff, A reference vector guided evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 773-791](https://doi.org/10.1109/TEVC.2016.2519378).

We checked the translated objectives, angular penalty, and periodic range adaptation against the authors’ environmental selection and adaptation procedures. MATLAB may produce zero vectors for constant columns. We preserve the corresponding original scale, clamp angular roundoff and allow a one-member population to regenerate by mutation. MetaMoo uses an exact-size simplex design by default.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rvea.py) · [Catalogue](index.md)
