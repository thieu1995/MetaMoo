# IM-MOEA

**Learn inverse Gaussian processes within angular regions.** Within each of `groups` regions, fit one-dimensional linear-kernel processes from objective values to randomly selected decision variables. `variables` limits the number of predicted coordinates per objective. Small regions use mutation only.

## Example

Run `python examples/algorithms/exam_immoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import IMMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use a few groups for a small population. Each region needs at least twice as many designs as
    # objectives to fit its models.
    model = IMMOEA(epoch=5, pop_size=24, seed=42, groups=3, variables=3)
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

[R. Cheng, Y. Jin, K. Narukawa, and B. Sendhoff, A multiobjective evolutionary algorithm using Gaussian process-based inverse modeling, IEEE Transactions on Evolutionary Computation, 2015, 19(6): 838-856](https://doi.org/10.1109/TEVC.2015.2395073).

The supplied Cheng et al. operator uses a zero mean, linear kernel and Gaussian observation noise of 0.01. We compute its rank-one posterior directly. Empty regions leave their slots unused. A remainder is distributed among the first regions so the population never exceeds the requested capacity. Coordinate sampling is capped at the problem dimension.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/immoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_immoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_immoea.py) · [Catalogue](index.md)
