# KTS

**Kriging search balancing objective quality and feasibility.** The correlation of indicator fitness and violation on elite designs switches between objective-only two-archive search and constrained coevolution. `modes` records the decision per epoch. Use signed inequality residuals so a surrogate can learn the boundary.

## Example

Run `python examples/algorithms/exam_kts.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import KTS, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use a small elite window when the initial design has fewer than 20 points. Each epoch adds up
    # to two trials.
    model = KTS(epoch=4, pop_size=16, seed=42, inner=3, batch=2, window=10)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # A constraint is satisfied at or below zero. Never assume a short run found feasibility.
    feasible = [a for a in front if a.cv == 0]
    if feasible:
        choice = min(feasible, key=lambda a: a.objectives[0])
        print("Feasible trade-offs", len(feasible))
        print("Lowest first objective among them", choice.objectives)
        print("Decision vector", choice.solution)
    else:
        print("Smallest total violation", min(a.cv for a in front))
```

## Reference and implementation review

[Z. Song, H. Wang, B. Xue, M. Zhang, and Y. Jin, Balancing objective optimization and constraint satisfaction in expensive constrained evolutionary multi-objective optimization, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3300181).

The supplied code indexes a fixed tail of the quality distribution. We clamp the window, handle zero variance explicitly and refit the constraint models in cooperative mode. The objective search uses the global Kriging predictions and the KTA2 sampling implementation. Both modes remove repeated sites prior to evaluation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/kts.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_kts.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_kts.py) · [Catalogue](index.md)
