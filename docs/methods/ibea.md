# IBEA

**Adaptive additive-epsilon indicator selection.** `kappa` controls exponential selection pressure (default 0.05). Smaller positive values penalize candidates that another member strongly outperforms. Fitness combines directed additive-epsilon comparisons after per-objective range normalization. During environmental selection the worst candidate is repeatedly removed while the scale stays fixed. Exposes the additive-epsilon variant for box constraints. Each generation evaluates N candidates.

## Example

Run `python examples/algorithms/exam_ibea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import IBEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # A smaller kappa makes large pairwise indicator differences more influential.
    model = IBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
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

[E. Zitzler and S. Kunzli, Indicator-based selection in multiobjective search, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2004, 832-842](https://www.sop.tik.ee.ethz.ch/publicationListFiles/zk2004a.pdf).

Zitzler and Künzli define a single maximum absolute indicator for adaptive scaling. The MATLAB routine computes column-specific maxima but uses the removed row's index into that vector to update every column. Those two operations can disagree. We use one scale, exclude self-contributions and aggregate in log space. Constant objectives contribute zero. Binary tournament winners have smaller log loss.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ibea.py) · [Catalogue](index.md)
