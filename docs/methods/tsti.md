# TSTI

**Rank proximity, crowding and violation before constrained strength selection.** The first 40% of the budget uses three indicators. `epsilon` adds a violation penalty to the joint proximity and density rank. Multiply it by `growth` after each first-stage generation. The second stage uses constrained SPEA2 fitness.

## Example

Run `python examples/algorithms/exam_tsti.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import TSTI, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Increasing growth raises the first-stage penalty more quickly. Each constraint is scaled by
    # its own maximum positive violation.
    model = TSTI(epoch=8, pop_size=16, seed=42, epsilon=0.05, growth=1.01)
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

[J. Dong, W. Gong, F. Ming, and L. Wang, A two-stage evolutionary algorithm based on three indicators for constrained multi-objective optimization, Expert Systems with Applications, 2022, 195: 116499](https://doi.org/10.1016/j.eswa.2022.116499).

The first-stage transformation and second-stage strength selector follow the three-indicator scheme of Dong et al. We normalize separate parent and offspring batches, then compute the violation tie-break on the combined pool. Constraints with zero range contribute zero, including the unconstrained case.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/tsti.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_tsti.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_tsti.py) · [Catalogue](index.md)
