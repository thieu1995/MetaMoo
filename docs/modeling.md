# Modeling a problem

Start with the values you control. Put them in `bounds`. The objective function receives a flat, encoded NumPy vector and returns two or more finite values in the order specified by `directions`. MetaMoo infers the objective count on the first evaluation. If evaluating your function is expensive, set `n_objs` explicitly so inspecting the count before solving does not call the function.

## A callable for continuous choices

```python
from metamoo import FloatVar, Problem, MOPSO

# Each coordinate sets one lamp's intensity. Use less power and raise the dimmest level.
task = Problem(
    FloatVar([0] * 3, [1] * 3, name="brightness"),
    objectives=lambda x: (x.sum(), x.min()),
    directions=("min", "max"),
)
solver = MOPSO(epoch=25, pop_size=40, seed=0)
solver.solve(task)
for plan in solver.best_front[:3]:
    print(plan.solution, plan.objectives)
```

For a model of how lamps contribute to the light at several desks, see the [lighting example](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mopso.py).

## Named variables and a custom class

Use a `Problem` subclass when evaluating a decision involves several steps or application data. In this example the decision combines an integer crew size and a real shift length. A larger crew finishes more work, but onboarding and coordination consume part of the shift.

```python
from metamoo import FloatVar, IntegerVar, NSGA2, Problem

class Shift(Problem):
    def objectives(self, x):
        decision = self.decode_solution(x)
        workers = decision["workers"]
        hours = decision["hours"]
        labor = workers * hours
        completed = workers * max(hours - 0.15 * (workers - 1), 0)
        return labor, completed

problem = Shift(
    [IntegerVar(1, 8, name="workers"), FloatVar(2, 8, name="hours")],
    directions=("min", "max"),
)
solver = NSGA2(30, 40, seed=7)
solver.solve(problem)
plan = max(solver.best_front, key=lambda a: a.objectives[1])
print(problem.decode_solution(plan.solution), plan.objectives)
```

Use distinct names for each group. `decode_solution` returns a dictionary with a scalar for one coordinate and a collection for a group. Decode inside both the objective and constraint functions whenever they depend on discrete values.

| Decisions | Classes | Modeling advice |
| --- | --- | --- |
| Levels or quantities | `FloatVar`, `IntegerVar` | Use one lower and upper bound per coordinate. |
| Subsets and switches | `BinaryVar`, `BoolVar` | Decode the mask before selecting rows or summing costs. See [project selection](methods/eag_moead.md). |
| Categories | `StringVar`, `MixedSetVar` | Supply a tuple of choices for each position via `valid_sets`. |
| Sequences | `PermutationVar` | Supply `valid_set` and choose order-aware operators such as `SwapMutator`. |
| Stochastic binary decisions | `TransferBinaryVar`, `TransferBoolVar` | Repair uses a transfer function. Seed the run for repeatable draws. |

For [many-objective](choosing.md) and surrogate methods, check the class's variable assumptions. Some operators need a continuous box and sparse methods often require zero to be a valid value in every coordinate.

## Batch evaluation

Supply `objectives_batch` to process a matrix of encoded decisions at once. Each result row must correspond to the input row at the same index. The solver uses this callable whenever supplied, including for single-row probes. MOEA/D updates its neighborhood immediately, so it evaluates one offspring at a time after initialization. Evaluation counts always refer to candidates.

```python
import numpy as np
from metamoo import FloatVar, Problem, NSGA2

def batch(x):
    return np.column_stack([(x**2).sum(axis=1), x.min(axis=1)])

problem = Problem(FloatVar(np.zeros(4), np.ones(4)),
                  objectives_batch=batch, directions=("min", "max"))
model = NSGA2(40, 50, seed=42)
model.solve(problem)
assert model.nfe_counter == 2050
```
