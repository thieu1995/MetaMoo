# MCEA-D

**Classifier-assisted decomposition with one margin model per direction.** Each neighbor nominates a distinct elite by weighted Chebyshev distance. A support vector classifier screens up to `inner` DE trials for each direction. The first positive trial or best fallback is evaluated.

## Example

Run `python examples/algorithms/exam_mcead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MCEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Four candidates compete for one real evaluation per direction. replacements limits how far
    # each success spreads.
    model = MCEAD(epoch=3, pop_size=14, seed=42, inner=4, replacements=2)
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

[T. Sonoda and M. Nakata, Multiple classifiers-assisted evolutionary algorithm based on decomposition for high-dimensional multi-objective problems, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3159000).

The supplied implementation assumes at least two neighbors even when the population is small. MetaMoo sets that lower bound, handles fixed coordinates and uses its own Gaussian soft-margin solver with median kernel width. Sites are added sequentially so later directions see previous improvements.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mcead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mcead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mcead.py) · [Catalogue](index.md)
