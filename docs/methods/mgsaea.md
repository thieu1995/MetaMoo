# MGSAEA

**Multigranularity surrogates for expensive constraints.** The objective-only stage ends when the ideal stabilizes over `gap` epochs. The next model fits aggregate violation if every constraint has been violated, individual active residuals if some have been violated, or just objectives in a feasible population.

## Example

Run `python examples/algorithms/exam_mgsaea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MGSAEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The short gap checks the ideal every two epochs. Inspect model.modes after solve to see which
    # constraints were modeled.
    model = MGSAEA(epoch=8, pop_size=16, seed=42, gap=2, inner=4, batch=2)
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

[Y. Zhang, H. Jiang, Y. Tian, H. Ma, and X. Zhang, Multigranularity surrogate modeling for evolutionary multiobjective optimization with expensive constraints, IEEE Transactions on Neural Networks and Learning Systems, 2023](https://doi.org/10.1109/TNNLS.2023.3297624).

The reference uses relative ideal movement and SPEA2 selection. We use an absolute denominator for signed objectives and normalize violations by their positive maxima to preserve the feasibility boundary. Training always includes the last batch. True evaluations alone enter the bounded result archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mgsaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mgsaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mgsaea.py) · [Catalogue](index.md)
