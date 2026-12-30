# WV-MOEA-P

**Search several preferred directions with stable matching.** Supply a vector or one nonnegative row of weights per preferred direction in `points`. `width` controls the spread of each local design. Reserve at least two individuals per group.

## Example

Run `python examples/algorithms/exam_wvmoeap.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import WVMOEAP
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Each row assigns weights in objective order. Swap the entries to target the opposite part of
    # the trade-off.
    model = WVMOEAP(epoch=5, pop_size=24, seed=42, points=[[0.8, 0.2], [0.2, 0.8]], width=0.05)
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

[X. Zhang, X. Jiang, and L. Zhang, A weight vector based multi-objective optimization algorithm with preference, Acta Electronica Sinica (Chinese), 2016, 44(11): 2639-2645](https://doi.org/10.3969/j.issn.0372-2112.2016.11.011).

The abstract specifies preference-guided decomposition. For the affine transformation, differential variation and stable matching we follow the supplied implementation. It indexes the neighbourhood by local row even for later groups. Here each group has its own local simplex and parent pool, with two neighbours available for small examples.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/wvmoeap.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_wvmoeap.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_wvmoeap.py) · [Catalogue](index.md)
