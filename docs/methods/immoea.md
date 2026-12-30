# IM-MOEA

**Learn inverse Gaussian processes within angular regions.** Within each of `groups` regions, fit one-dimensional linear-kernel processes from objective values to randomly selected decision variables. `variables` limits the number of predicted coordinates per objective. Small regions use mutation only.

## Example

Run `python examples/algorithms/exam_immoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import IMMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Use a few groups for a small population. Each region needs at least twice as many designs as
    # objectives to fit its models.
    model = IMMOEA(epoch=5, pop_size=24, seed=42, groups=3, variables=3)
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
```

## Reference and implementation review

[R. Cheng, Y. Jin, K. Narukawa, and B. Sendhoff, A multiobjective evolutionary algorithm using Gaussian process-based inverse modeling, IEEE Transactions on Evolutionary Computation, 2015, 19(6): 838-856](https://doi.org/10.1109/TEVC.2015.2395073).

The supplied Cheng et al. operator uses a zero mean, linear kernel and Gaussian observation noise of 0.01. We compute its rank-one posterior directly. Empty regions leave their slots unused. A remainder is distributed among the first regions so the population never exceeds the requested capacity. Coordinate sampling is capped at the problem dimension.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/immoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_immoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_immoea.py) · [Catalogue](index.md)
