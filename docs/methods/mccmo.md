# MCCMO

**Merge cooperating constraint populations as their searches stabilize.** One unconstrained helper explores the front, one archive enforces all constraints and each initial auxiliary population specializes in a single residual. `groups` maps constraint-index tuples to the currently active populations and fitness values.

## Example

Run `python examples/algorithms/exam_mccmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MCCMO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use separate residuals for the two limits so that each starts with its own population. Switch
    # variation to 'de' for differential evolution.
    model = MCCMO(epoch=8, pop_size=16, seed=42, variation="ga")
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

[J. Zou, R. Sun, Y. Liu, Y. Hu, S. Yang, J. Zheng, and K. Li, A multi-population evolutionary algorithm using new cooperative mechanism for solving multi-objective problems with multi-constraint, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3260306).

Zou et al. motivate cooperation and adaptive merging for multiple constraints. The supplied implementation decides between genetic and differential operators by benchmark class name. We expose that choice explicitly. Merging requires at least one jointly feasible member per group. A stalled infeasible group restarts and counts its fresh evaluations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mccmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mccmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mccmo.py) · [Catalogue](index.md)
