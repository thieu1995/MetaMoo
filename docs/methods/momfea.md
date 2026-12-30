# MO-MFEA

**Share a normalized decision space across multiple optimization tasks.** Pass auxiliary `Problem` objects in `tasks` and call `solve(main)`. The total `pop_size` is divided across all tasks. `rmp` sets the probability of cross-task mating. `best_front` refers to the primary problem and `task_fronts` preserves every task in order.

## Example

Run `python examples/algorithms/exam_momfea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOMFEA, FloatVar, Problem


def build():
    # Each task has its own bounds, objectives and physical units.
    main = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    other = Problem(FloatVar([-1] * 3, [2] * 3), objectives=lambda x: (x @ x, abs(x.sum() - 2)))
    # Set rmp=0 to suppress cross-task mating. Here half of unlike pairs may exchange information.
    solver = MOMFEA(epoch=6, pop_size=24, tasks=[other], seed=42, rmp=0.5)
    return main, solver


if __name__ == "__main__":
    main, solver = build()
    solver.solve(main)
    # Keep trade-offs separate. Each list uses its own problem's objective units.
    for i, front in enumerate(solver.task_fronts):
        print("Task", i, "trade-offs", len(front), "example design", front[0].solution)
    print("Total evaluations", solver.nfe_counter)
```

## Reference and implementation review

[A. Gupta, Y. Ong, L. Feng, and K. C. Tan, Multiobjective multifactorial optimization in evolutionary multitasking, IEEE Transactions on Cybernetics, 2017, 47(7): 1652-1665](https://doi.org/10.1109/TCYB.2016.2554622).

Gupta et al. use factorial ranks, assortative mating and task inheritance. The supplied code stores the skill factor as the last decision. Here task identity is separate from the normalized genes so neither crossover nor repair can overwrite it. Each offspring is evaluated on its inherited task only and constrained selection takes place within tasks.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/momfea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_momfea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_momfea.py) · [Catalogue](index.md)
