# SMS-EGO

**Use optimistic Kriging predictions to maximize S-metric improvement.** Initialization uses 11D−1 Latin hypercube points by default. One trial is evaluated per epoch. `alpha` multiplies predictive standard deviation and `inner` controls the genetic maximization of the acquisition. The acquisition penalizes dominated and epsilon-dominated predictions. Up to three objectives use exact box volumes. Higher dimensions use common seeded samples.

## Example

Run `python examples/algorithms/exam_smsego.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SMSEGO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Fit on 15 observations and search for predicted hypervolume gain for four inner iterations.
    model = SMSEGO(epoch=3, pop_size=12, seed=42, initial=15, inner=4)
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

[W. Ponweiser, T. Wagner, D. Biermann, and M. Vincze, Multiobjective optimization on a limited budget of evaluations using model-assisted S-metric selection, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2008, 784-794](https://doi.org/10.1007/978-3-540-87700-4_78).

The paper motivates the model-assisted S-metric and lower confidence bounds. We retain the snapshot’s epsilon schedule and use a configurable confidence multiplier (default 1.96). Its special two-dimensional endpoint formula can include area already covered. We subtract the exact overlap, treat weakly dominated points consistently, and add a positive margin to the reference point even when all costs are negative.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/smsego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_smsego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_smsego.py) · [Catalogue](index.md)
