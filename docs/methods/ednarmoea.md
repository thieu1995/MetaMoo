# EDN-ARMOEA

**Select expensive evaluations using dropout uncertainty and adaptive reference coverage.** For real-valued unconstrained problems, each epoch runs `inner` surrogate generations and evaluates up to `batch` cluster representatives. `initial` defaults to 11 times the decision dimension minus one. Increase `draws` for less noisy estimates or `steps` for longer training.

## Example

Run `python examples/algorithms/exam_ednarmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EDNARMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Use 30 initial evaluations and at most 3 more per epoch. The short inner search and training
    # schedule keep this demo quick.
    model = EDNARMOEA(epoch=3, pop_size=24, seed=42, initial=30, batch=3, inner=3, steps=12, draws=10)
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

[D. Guo, X. Wang, K. Gao, Y. Jin, J. Ding, and T. Chai. Evolutionary optimization of high-dimensional multiobjective and many-objective expensive problems assisted by a dropout neural network. IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(4): 2084-2097](https://doi.org/10.1109/TSMC.2020.3044418).

The paper couples a dropout model with adaptive model management. The supplied code calls the uncertainty MSE but returns a standard deviation. This implementation uses the latter, retains input and hidden dropout, ReLU and tanh, and switches between uncertainty and distance to the origin using the drop in coverage. It uses Adam and shorter configurable training runs, keeps costs in consistent coordinates across updates and excludes already sampled points. Only real observations enter the result archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ednarmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ednarmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ednarmoea.py) · [Catalogue](index.md)
