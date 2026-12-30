# ENS-MOEA-D

**Learn a distribution over MOEA/D neighborhood sizes.** Each subproblem draws a size for the epoch. Five allocation rounds count one success per offspring that replaced at least one incumbent. `learning_period` specifies how many epochs inform the next draw. The default pool is 25, 50, 75 and 100, scaled down for populations below 100.

## Example

Run `python examples/algorithms/exam_ens_moead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import ENSMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # The solver learns which of three neighborhood sizes yields successful replacements.
    model = ENSMOEAD(epoch=5, pop_size=24, seed=42, sizes=(3, 6, 12), learning_period=3)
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

[S. Zhao, P. N. Suganthan and Q. Zhang, Decomposition-Based Multiobjective Evolutionary Algorithm With an Ensemble of Neighborhood Sizes, IEEE Transactions on Evolutionary Computation 16(3), 2012, 442–446](https://doi.org/10.1109/TEVC.2011.2166159).

The article metadata and the [CEC tutorial, slides 113–115](https://cec2017.org/files/tutorials/DEET.pdf#page=113) support per-subproblem sampling and success probabilities. MATLAB resets counts at block boundaries and can divide by zero for unused sizes. MetaMoo uses a rolling learning window, uniform fallback if no size succeeded, and a small probability floor. Explicit sizes must fit the population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ens_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ens_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ens_moead.py) · [Catalogue](index.md)
