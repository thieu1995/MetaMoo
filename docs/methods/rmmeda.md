# RM-MEDA

**Sample locally linear models of the Pareto set.** `clusters` sets the upper limit on the number of local PCA models. Each model samples an expanded principal rectangle and adds Gaussian residual noise. The split front is pruned by repeatedly recomputing crowding.

## Example

Run `python examples/algorithms/exam_rmmeda.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RMMEDA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Start with a few clusters so that each local model sees enough designs to estimate its
    # principal directions.
    model = RMMEDA(epoch=5, pop_size=24, seed=42, clusters=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[Q. Zhang, A. Zhou, and Y. Jin, RM-MEDA: A regularity model-based multiobjective estimation of distribution algorithm, IEEE Transactions on Evolutionary Computation, 2008, 12(1): 41-63](https://doi.org/10.1109/TEVC.2007.894202).

The source implements the local principal-component model in Zhang et al. Its volume normalization is undefined if every cluster collapses. Here volumes fall back to equal weights, subspaces are capped at the decision dimension and the SVD residual replaces a full covariance eigendecomposition.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rmmeda.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rmmeda.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rmmeda.py) · [Catalogue](index.md)
