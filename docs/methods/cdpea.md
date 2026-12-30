# c-DPEA

**Couple strict and regionally penalized populations for constrained problems.** Both groups rank convergence by dominance strength and diversity by order within each reference region. The secondary penalty depends on the fraction of objective vectors outside the main population. `auxiliary` exposes this second population.

## Example

Run `python examples/algorithms/exam_cdpea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CDPEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Each epoch shares a single batch of children between both populations. Use pop_size to set the
    # size of each group.
    model = CDPEA(epoch=5, pop_size=24, seed=42)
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

[M. Ming, A. Trivedi, R. Wang, D. Srinivasan and T. Zhang. A dual-population-based evolutionary algorithm for constrained multiobjective optimization. IEEE Transactions on Evolutionary Computation, 2021, 25(4), 739–753](https://doi.org/10.1109/TEVC.2021.3066301).

The two regional penalty rules and overlapping-population schedule follow the supplied implementation. The exponent uses a bounded logarithm to avoid overflow in long runs and no penalty is applied to a fully feasible region. This citation includes the fifth author missing from the MATLAB header.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cdpea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cdpea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cdpea.py) · [Catalogue](index.md)
