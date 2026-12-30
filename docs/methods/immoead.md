# IM-MOEA-D

**Route inverse-model trials to their best decomposition neighbourhood.** Cluster objective vectors with seeded k-means, then apply [IM-MOEA](immoea.md) inverse models within each cluster. Each new design competes with neighbours of its best Tchebycheff direction. `groups` controls local training and `n_neighbors` controls replacement.

## Example

Run `python examples/algorithms/exam_immoead.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import IMMOEAD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Set groups small enough to train the inverse model. A trial can replace several nearby
    # incumbents without being reevaluated.
    model = IMMOEAD(epoch=5, pop_size=24, seed=42, groups=3, n_neighbors=4)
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

[L. R. C. Farias and A. F. R. Araujo, IM-MOEA/D: An Inverse Modeling Multi-Objective Evolutionary Algorithm Based on Decomposition, IEEE International Conference on Systems, Man, and Cybernetics, 2021](https://doi.org/10.1109/SMC52423.2021.9658650).

The clustering and post-generation assignment to scalar subproblems match the supplied Farias and Araujo variant. We update the ideal from the complete batch before matching. The common inverse operator uses an analytic linear-kernel posterior and the shared decomposition engine keeps a bounded archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/immoead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_immoead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_immoead.py) · [Catalogue](index.md)
