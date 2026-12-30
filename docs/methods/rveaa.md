# RVEAa

**Regenerate empty reference directions to explore irregular fronts.** The first N vectors follow RVEA’s scale adaptation. A second set of N unit vectors explores the front and changes after each generation. The working population can exceed N. Angular truncation limits final output to N, with N evaluations per epoch.

## Example

Run `python examples/algorithms/exam_rveaa.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, RVEAa


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # Adapt every 20% of the run and regenerate unused directions to explore new regions.
    model = RVEAa(epoch=8, pop_size=24, seed=42, fr=0.2)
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

Section VI and Algorithm 4 describe preserving occupied exploratory vectors and regenerating empty ones in the translated objective range. We retain MATLAB’s angular truncation and filter by constrained dominance to avoid losing feasible points to infeasible dominators. We normalize regenerated vectors and use positive fallback spans when objectives collapse.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rveaa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rveaa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rveaa.py) · [Catalogue](index.md)
