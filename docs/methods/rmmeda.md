# RM-MEDA

**Sample locally linear models of the Pareto set.** `clusters` sets the upper limit on the number of local PCA models. Each model samples an expanded principal rectangle and adds Gaussian residual noise. The split front is pruned by repeatedly recomputing crowding.

## Example

Run `python examples/algorithms/exam_rmmeda.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import RMMEDA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Start with a few clusters so that each local model sees enough designs to estimate its
    # principal directions.
    model = RMMEDA(epoch=5, pop_size=24, seed=42, clusters=4)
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

[Q. Zhang, A. Zhou, and Y. Jin, RM-MEDA: A regularity model-based multiobjective estimation of distribution algorithm, IEEE Transactions on Evolutionary Computation, 2008, 12(1): 41-63](https://doi.org/10.1109/TEVC.2007.894202).

The source implements the local principal-component model in Zhang et al. Its volume normalization is undefined if every cluster collapses. Here volumes fall back to equal weights, subspaces are capped at the decision dimension and the SVD residual replaces a full covariance eigendecomposition.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rmmeda.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rmmeda.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rmmeda.py) · [Catalogue](index.md)
