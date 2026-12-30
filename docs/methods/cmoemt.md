# CMOEMT

**Transfer designs between three tasks with different constraint handling.** Constrained and unconstrained genetic tasks share offspring with a push–pull decomposition task. From halfway through the run the two genetic selectors also consider incumbents from the other tasks. `delta` controls local differential mating.

## Example

Run `python examples/algorithms/exam_cmoemt.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOEMT, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use the main population for feasible decisions. model.decomposition.pop and model.helper are
    # the transfer sources.
    model = CMOEMT(epoch=8, pop_size=16, seed=42, delta=0.9, window=3)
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

[F. Ming, W. Gong, L. Wang, and L. Gao, Constrained multi-objective optimization via multitasking and knowledge transfer, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3230822).

The three strategies and two levels of transfer follow Ming et al. The source samples five groups of subproblems with boundary and middle directions. A small population can give a negative random-sample count. We split an exact budget across five groups, cycling the priority directions where necessary.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmoemt.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmoemt.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmoemt.py) · [Catalogue](index.md)
