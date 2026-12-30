# EIM-EGO

**Evaluate the expected improvement matrix against every current Pareto point.** Set `criterion` to `euclidean`, `max` or `hypervolume`. The acquisition score is the smallest aggregated improvement over all incumbent Pareto points. `initial` defaults to 11D − 1. Each epoch adds one real observation. `pop_size` and `inner` control the acquisition search.

## Example

Run `python examples/algorithms/exam_eimego.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import EIMEGO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use the hypervolume reduction of expected improvement. Inner steps only query the predictor.
    model = EIMEGO(epoch=3, pop_size=24, seed=42, criterion="hypervolume", initial=20, inner=5)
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

[D. Zhan, Y. Cheng, and J. Liu, Expected improvement matrix-based infill criteria for expensive multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(6): 956-975](https://doi.org/10.1109/TEVC.2017.2697503).

The publication proposes matrix-based infill. The three reductions in the MATLAB code operate across objectives before taking the minimum over incumbent points. We reproduce those reductions, including the normalized 1.1 hypervolume reference. Zero predictive variance uses the deterministic improvement limit. The inner search uses MetaMoo’s GA and Gaussian Kriging without the fixed 100 by 100 budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/eimego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_eimego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_eimego.py) · [Catalogue](index.md)
