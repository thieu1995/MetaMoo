# Mixed objectives and constraints

## Choose a direction for each objective

MetaMoo minimizes all objectives by default. For a cost and a benefit, return both in their natural units and supply `directions=("min", "max")`. The order must match the objective vector.

## Hard constraints

A constraint returns one or more signed residuals. Values at or below zero satisfy the requirement. For a material limit of 1.2 use `x.sum() - 1.2`. For a minimum share of 0.2 use `0.2 - x[0]`. For an equality within a tolerance use `abs(h(x)) - tolerance`.

```python
from metamoo import CCMO, FloatVar, Problem

# Choose two ingredient quantities. Minimize cost and maximize product yield.
task = Problem(
    FloatVar([0, 0], [1, 1], name="ingredients"),
    objectives=lambda x: (2 * x[0] + x[1], x.prod()),
    directions=("min", "max"),
    constraints=lambda x: (x.sum() - 1.2, 0.2 - x[0]),
)
solver = CCMO(epoch=20, pop_size=32, seed=42)
solver.solve(task)
feasible = [a for a in solver.best_front if a.cv == 0]
if feasible:
    best = max(feasible, key=lambda a: a.objectives[1])
    print("Ingredients", task.decode_solution(best.solution))
    print("Cost and yield", best.objectives)
else:
    print("Smallest total violation", min(a.cv for a in solver.best_front))
```

[NSGA-II](methods/nsga2.md) uses feasibility in selection. [CCMO](methods/ccmo.md) maintains a second population that explores the objective space without imposing constraints. [URCMO](methods/urcmo.md) adapts the transfer of solutions between these searches. Check each solver's documentation before using constraints.

## Interpret a solution

- `agent.violations` stores the original residuals and `agent.cv` sums their positive parts. Scale residuals of different units before summing if one unit would dominate the others.
- `agent.objectives`, `model.history` and plots keep your original units and signs. Use these values to select a design or explain the decision.
- `agent.costs` and `model.pop.get_costs()` give the minimization coordinates used internally. For a cost and a reward they contain the cost and the negated reward. Avoid negating a reward yourself when using `"max"`.

For a matrix of designs, pass `objectives_batch` and `constraints_batch` with one row per candidate. See [batch evaluation](modeling.md#batch-evaluation).
