# EIM-EGO

**Evaluate the expected improvement matrix against every current Pareto point.** Set `criterion` to `euclidean`, `max` or `hypervolume`. The acquisition score is the smallest aggregated improvement over all incumbent Pareto points. `initial` defaults to 11D − 1. Each epoch adds one real observation. `pop_size` and `inner` control the acquisition search.

## Example

Run `python examples/algorithms/exam_eimego.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EIMEGO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Use the hypervolume reduction of expected improvement. Inner steps only query the predictor.
    model = EIMEGO(epoch=3, pop_size=24, seed=42, criterion="hypervolume", initial=20, inner=5)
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

[D. Zhan, Y. Cheng, and J. Liu, Expected improvement matrix-based infill criteria for expensive multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(6): 956-975](https://doi.org/10.1109/TEVC.2017.2697503).

The publication proposes matrix-based infill. The three reductions in the MATLAB code operate across objectives before taking the minimum over incumbent points. We reproduce those reductions, including the normalized 1.1 hypervolume reference. Zero predictive variance uses the deterministic improvement limit. The inner search uses MetaMoo’s GA and Gaussian Kriging without the fixed 100 by 100 budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/eimego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_eimego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_eimego.py) · [Catalogue](index.md)
