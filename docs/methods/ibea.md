# IBEA

**Adaptive additive-epsilon indicator selection.** `kappa` controls exponential selection pressure (default 0.05). Smaller positive values penalize candidates that another member strongly outperforms. Fitness combines directed additive-epsilon comparisons after per-objective range normalization. During environmental selection the worst candidate is repeatedly removed while the scale stays fixed. Exposes the additive-epsilon variant for box constraints. Each generation evaluates N candidates.

## Example

Run `python examples/algorithms/exam_ibea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import IBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # A smaller kappa makes large pairwise indicator differences more influential.
    model = IBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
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

[E. Zitzler and S. Kunzli, Indicator-based selection in multiobjective search, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2004, 832-842](https://www.sop.tik.ee.ethz.ch/publicationListFiles/zk2004a.pdf).

Zitzler and Künzli define a single maximum absolute indicator for adaptive scaling. The MATLAB routine computes column-specific maxima but uses the removed row's index into that vector to update every column. Those two operations can disagree. We use one scale, exclude self-contributions and aggregate in log space. Constant objectives contribute zero. Binary tournament winners have smaller log loss.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ibea.py) · [Catalogue](index.md)
