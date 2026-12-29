# Minimize cost and maximize reward

**Development feature for 0.2.0.** With 0.1.0, return negative reward and restore its sign for presentation. In the development version, choose one convention per problem. If you specify directions, return the original reward.

```python
from metamoo import FloatVar, NSGA2, Problem

p = Problem(FloatVar(0, 1), objectives=lambda x: (x[0]**2, x[0]),
            directions=("min", "max"))
solver = NSGA2(20, 40, seed=42)
solver.solve(p)
print(solver.best_front[0].objectives)  # cost, reward
print(solver.best_front[0].costs)       # cost, negative reward
```

The order of directions follows the order of objective values. Without directions every objective is minimized. Dominance, reference association, density and decomposition use minimization coordinates. Population matrices from `get_objectives()`, history, plots and the interactive chooser retain raw values. Supply `tpf` in original units. Euclidean distances are unchanged by reflecting an axis. For an external minimization-only hypervolume calculation, transform the approximation, reference front and reference point together. The reference point must be worse along every axis.

## Why these conventions?

| Framework | Handling of maximization |
| --- | --- |
| [pymoo](https://pymoo.org/getting_started/part_2.html) | Negate each reward in the objective function. |
| [DEAP](https://deap.readthedocs.io/en/master/tutorials/basic/part1.html) | Use positive fitness weights for rewards and negative weights for costs. |
| [Optuna](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.create_study.html) | Pass a sequence of directions to the study. |
| [MOEA Framework](https://moeaframework.org/javadoc/org/moeaframework/core/objective/Maximize.html) | Expose a maximization objective with a canonical minimized value. |

For Pareto comparisons, maximizing a reward is exactly equivalent to minimizing its negative. Exposing both representations keeps output interpretable without duplicating the selection algorithms. Signs encode direction only. They do not assign importance to objectives.
