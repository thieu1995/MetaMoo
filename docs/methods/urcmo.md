# URCMO

**Constrained coevolution guided by front relationships.** The first stage measures transfer success from an unconstrained helper. At `warmup` evaluations, feasibility and mutual dominance classify the two fronts. The helper then uses uniform transfer, cross-population p-best attraction or a mix with GA.

## Example

Run `python examples/algorithms/exam_urcmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import URCMO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Warmup counts both populations including initialization. At 16 members each, 96 evaluations
    # cover two updates.
    model = URCMO(epoch=8, pop_size=16, seed=42, warmup=96)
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

[J. Liang, K. Qiao, K. Yu, B. Qu, C. Yue, W. Guo, and L. Wang, Utilizing the relationship between unconstrained and constrained Pareto fronts for constrained multi-objective optimization, IEEE Transactions on Cybernetics, 2022](https://doi.org/10.1109/TCYB.2022.3163759).

The supplied implementation switches at 10,000 evaluations and assumes an even population. Here the switch is configurable and odd sizes split without losing children. Distinct donors exclude the actual target and constant success series contribute zero. Both populations share children but only the primary uses constraint violations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/urcmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_urcmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_urcmo.py) · [Catalogue](index.md)
