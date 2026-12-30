# SMS-EMOA

**Delete the smallest exclusive hypervolume contributor on the worst front.** Each epoch inserts N children one by one. For two objectives the default protects unique end points when an interior point exists. With `protect_extremes=False` all members compete using a finite reference. Contributions are exact through three objectives, then estimated with `samples` common random points.

## Example

Run `python examples/algorithms/exam_smsemoa.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SMSEMOA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Protect extreme points when selecting which hypervolume contributor to remove.
    model = SMSEMOA(epoch=5, pop_size=24, seed=42, protect_extremes=True)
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

[M. Emmerich, N. Beume, and B. Naujoks, An EMO algorithm using the hypervolume measure as selection criterion, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2005, 62-76](https://doi.org/10.1007/978-3-540-31880-4_5).

The 2005 paper and [2007 journal article](https://doi.org/10.1016/j.ejor.2006.08.008) motivate steady-state S-metric selection. We use the last-front rule and two-dimensional endpoint protection of the snapshot. Its incremental ranking can treat equal objectives as dominance. We recompute ranks, reject duplicate vectors first and add a strictly positive reference margin. Unlike the MATLAB sampling branch we compute three-dimensional contributions exactly.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/smsemoa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_smsemoa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_smsemoa.py) · [Catalogue](index.md)
