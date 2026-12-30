# HHC-MMEA

**Hybrid hierarchical clustering for sparse multimodal fronts.** Groups split at distant frontier masks and merge when their active coordinates overlap. Local guidance vectors learn from Hamming neighborhoods. Use real variables whose bounds include zero or binary variables.

## Example

Run `python examples/algorithms/exam_hhcmmea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import HHCMMEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each coordinate controls a sensor. Zero turns it off, one runs it at full power.
    # Six locations carry most of the signal. Weak sensors can be left inactive.
    signal = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5] + [0.02] * 24)

    def objectives(x):
        power = x.mean()
        loss = signal @ (1 - x) ** 2 / signal.sum()
        return power, loss

    problem = Problem(FloatVar([0.0] * 30, [1.0] * 30, name="power"), objectives=objectives)

    # Lower min_group for this small population. Each probe pass evaluates every coordinate
    # separately.
    model = HHCMMEA(epoch=5, pop_size=32, seed=42, probes=1, min_group=12, interval=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Both costs are fractions. Minimize the larger one to select a compromise.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Active sensor indices", np.flatnonzero(plan.solution > 0))
    print("Power fraction and signal loss", plan.objectives)
```

## Reference and implementation review

[Z. Ding, L. Cao, L. Chen, D. Sun, X. Zhang, and Z. Tao, Large-scale multimodal multiobjective evolutionary optimization based on hybrid hierarchical clustering, Knowledge-Based Systems, 2023, 266: 110398](https://doi.org/10.1016/j.knosys.2023.110398).

The supplied procedure combines sparse feature probes with periodic divisive and agglomerative steps. We preserve each group's head count between splits instead of random rebalancing. Front masks vote directly on active coordinates, with a majority cutoff replacing the extra two-means call. Empty supports and singleton groups are guarded.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/hhcmmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_hhcmmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_hhcmmea.py) · [Catalogue](index.md)
