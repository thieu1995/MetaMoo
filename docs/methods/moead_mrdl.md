# MOEA-D-MRDL

**Gate neighborhood replacements by maximum relative diversity loss.** Each batch supplies convergence directions from successful replacements. `gamma` limits the largest ratio of old to new perpendicular distance across all stored directions. A log-linear trend on moving means of length `window` adjusts SBX and Gaussian exploration. Use continuous decision variables.

## Example

Run `python examples/algorithms/exam_moead_mrdl.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADMRDL
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # The four-step window stores successful directions for the diversity-loss test.
    model = MOEADMRDL(epoch=5, pop_size=24, seed=42, gamma=20, window=4)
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

[S. B. Gee, K. C. Tan, V. A. Shim, and N. R. Pal, Online diversity assessment in evolutionary multiobjective optimization: A geometrical perspective, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 542-559](https://doi.org/10.1109/TEVC.2014.2353672).

The publication abstract confirms online geometric diversity assessment in MOEA/D. Projection ratios, the all-neighbors gate and the predictor follow the MATLAB helpers. An empty first generation leaves the predictor idle. A zero-to-zero projection has ratio one and a collapse from positive distance to zero is rejected. A single observation gives a constant forecast. These choices avoid undefined cosine, mean and least-squares calculations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_mrdl.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_mrdl.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_mrdl.py) · [Catalogue](index.md)
