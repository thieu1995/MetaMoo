# MSCEA

**Evolve a helper problem with separate constraint boundaries.** `power` determines how long the per-constraint tolerances stay high. The primary task favors low violation and the helper can trade shifted density against violation. An increase in the helper's worst violation delays its decay schedule.

## Example

Run `python examples/algorithms/exam_mscea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MSCEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Compare model.limits[0] and model.limits[1] after solving. Their entries follow the constraint
    # order in the problem.
    model = MSCEA(epoch=8, pop_size=16, seed=42, power=5)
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

[Y. Zhang, Y. Tian, H. Jiang, X. Zhang, and Y. Jin, Design and analysis of helper-problem-assisted evolutionary algorithm for constrained multiobjective optimization, Information Sciences, 2023, 648: 119547](https://doi.org/10.1016/j.ins.2023.119547).

Zhang et al. analyze helper-problem selection. The two branches in the source use the objective matrix or shifted density depending on how many candidates pass the current limits. We compute the exponential schedule in normalized time, keep separate delays and fall back to the primary front when the feasible archive is empty.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mscea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mscea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mscea.py) · [Catalogue](index.md)
