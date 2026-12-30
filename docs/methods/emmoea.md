# EMMOEA

**Select expensive evaluations by expected indicator improvement.** `inner` generations search on predicted objectives. A second Gaussian model scores the balance between distance to the ideal and distance to the nearest neighbour. Only the best new candidate is evaluated per epoch.

## Example

Run `python examples/algorithms/exam_emmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EMMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Set initial to the number of affordable training evaluations. Five epochs use five additional
    # calls.
    model = EMMOEA(epoch=5, pop_size=24, seed=42, initial=16, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select the closest available design to a desired size and distortion.
    target = np.array([0.4, 0.2])
    plan = min(front, key=lambda a: np.linalg.norm(a.objectives - target))
    print("Detail per layer", plan.solution.round(2))
    print("Size and distortion", plan.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[S. Qin, C. Sun, Q. Liu, and Y. Jin, A performance indicator-based infill criterion for expensive multi-/many-objective optimization, IEEE Transactions on Evolutionary Computation, 2023, 27(4): 1085-1099](https://doi.org/10.1109/TEVC.2023.3237605).

Qin et al. propose expected improvement of a performance indicator. The supplied implementation can repeatedly nominate an existing point, and identical outcomes leave the spacing term infinite. We filter known sites before infill, set missing spacing to zero and use the deterministic improvement limit at zero predictive variance.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/emmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_emmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_emmoea.py) · [Catalogue](index.md)
