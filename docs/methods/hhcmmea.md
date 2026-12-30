# HHC-MMEA

**Hybrid hierarchical clustering for sparse multimodal fronts.** Groups split at distant frontier masks and merge when their active coordinates overlap. Local guidance vectors learn from Hamming neighborhoods. Use real variables whose bounds include zero or binary variables.

## Example

Run `python examples/algorithms/exam_hhcmmea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import HHCMMEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Lower min_group for this small population. Each probe pass evaluates every coordinate
    # separately.
    model = HHCMMEA(epoch=5, pop_size=32, seed=42, probes=1, min_group=12, interval=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[Z. Ding, L. Cao, L. Chen, D. Sun, X. Zhang, and Z. Tao, Large-scale multimodal multiobjective evolutionary optimization based on hybrid hierarchical clustering, Knowledge-Based Systems, 2023, 266: 110398](https://doi.org/10.1016/j.knosys.2023.110398).

The supplied procedure combines sparse feature probes with periodic divisive and agglomerative steps. We preserve each group's head count between splits instead of random rebalancing. Front masks vote directly on active coordinates, with a majority cutoff replacing the extra two-means call. Empty supports and singleton groups are guarded.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/hhcmmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_hhcmmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_hhcmmea.py) · [Catalogue](index.md)
