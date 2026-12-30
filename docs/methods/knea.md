# KnEA

**Prefer knees of each nondominated front within adaptive neighborhoods.** A knee is a local trade-off with high signed distance from the plane through extreme points. `rate` controls the target fraction of knees. The Boolean array `knees` indexes the final population.

## Example

Run `python examples/algorithms/exam_knea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, KnEA, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Try rate=0.5 to target roughly half the front as knees. These candidates can help narrow a
    # decision maker's shortlist.
    model = KnEA(epoch=5, pop_size=24, seed=42, rate=0.5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Inspect a plan whose average training effort is near half of the full program.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    print("Intensity for each skill", plan.solution.round(2))
    print("Mean effort and the two team skill gaps", plan.objectives)
```

## Reference and implementation review

[X. Zhang, Y. Tian, and Y. Jin, A knee point-driven evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(6): 761-776](https://doi.org/10.1109/TEVC.2014.2378512).

The MATLAB tournament uses fixed 3–2–1 weights. Equations 1–3 instead weight neighbors by inverse deviation from their mean distance. This port uses the equations with a zero-deviation limit, pairwise dominance and the paper's initial radius and ratio. A greedy neighborhood keeps its best representative even if it is the last candidate. Least squares handles singular extreme matrices.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/knea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_knea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_knea.py) · [Catalogue](index.md)
