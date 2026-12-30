# IM-MOEA-D

**Route inverse-model trials to their best decomposition neighbourhood.** Cluster objective vectors with seeded k-means, then apply [IM-MOEA](immoea.md) inverse models within each cluster. Each new design competes with neighbours of its best Tchebycheff direction. `groups` controls local training and `n_neighbors` controls replacement.

## Example

Run `python examples/algorithms/exam_immoead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import IMMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Set groups small enough to train the inverse model. A trial can replace several nearby
    # incumbents without being reevaluated.
    model = IMMOEAD(epoch=5, pop_size=24, seed=42, groups=3, n_neighbors=4)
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

[L. R. C. Farias and A. F. R. Araujo, IM-MOEA/D: An Inverse Modeling Multi-Objective Evolutionary Algorithm Based on Decomposition, IEEE International Conference on Systems, Man, and Cybernetics, 2021](https://doi.org/10.1109/SMC52423.2021.9658650).

The clustering and post-generation assignment to scalar subproblems match the supplied Farias and Araujo variant. We update the ideal from the complete batch before matching. The common inverse operator uses an analytic linear-kernel posterior and the shared decomposition engine keeps a bounded archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/immoead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_immoead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_immoead.py) · [Catalogue](index.md)
