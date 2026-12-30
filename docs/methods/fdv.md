# FDV

**Refine a fuzzy grid before switching to full precision.** `rate` is the fraction of the evaluation schedule that applies fuzzy rounding. `acceleration` controls how quickly extra decimal places are introduced. Supported `base` engines are `lmocso`, `cmopso`, `nsga2`, `nsga3` and `moead`.

## Example

Run `python examples/algorithms/exam_fdv.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FDV
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Try base='lmocso' for a competitive swarm. Change rate to zero to disable rounding for all
    # offspring.
    model = FDV(epoch=5, pop_size=24, seed=42, base="nsga2", rate=0.8, acceleration=0.4)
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

[X. Yang, J. Zou, S. Yang, J. Zheng, and Y. Liu, A fuzzy decision variables framework for large-scale multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2021](https://doi.org/10.1109/TEVC.2021.3118593).

The fuzzy membership comparison in Yang et al. and the MATLAB routine chooses the nearer decimal grid boundary in normalized coordinates. We compute this directly with upward ties to avoid reciprocal singularities. A shared repair step covers all five engines, including CMOPSO whose supplied call omits the problem. The schedule uses epoch progress and MetaMoo's native engines.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/fdv.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_fdv.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_fdv.py) · [Catalogue](index.md)
