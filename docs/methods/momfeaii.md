# MO-MFEA-II

**Learn a symmetric matrix of task transfer probabilities.** Use the same `tasks` list as [MO-MFEA](momfea.md). Each pair fits a two-component mixture over the shared coordinates. Inspect `transfer` after solving to see the last mating probabilities. Rejected transfers use a partner from the same task.

## Example

Run `python examples/algorithms/exam_momfeaii.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOMFEAII, FloatVar, Problem


def build():
    # Each task has its own bounds, objectives and physical units.
    main = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    other = Problem(FloatVar([-1] * 3, [2] * 3), objectives=lambda x: (x @ x, abs(x.sum() - 2)))
    # Each pair learns its own transfer probability from the current populations.
    solver = MOMFEAII(epoch=6, pop_size=24, tasks=[other], seed=42)
    return main, solver


if __name__ == "__main__":
    main, solver = build()
    solver.solve(main)
    # Keep trade-offs separate. Each list uses its own problem's objective units.
    for i, front in enumerate(solver.task_fronts):
        print("Task", i, "trade-offs", len(front), "example design", front[0].solution)
    print("Total evaluations", solver.nfe_counter)
    print("Transfer probabilities", solver.transfer)
```

## Reference and implementation review

[K. K. Bali, A. Gupta, Y. Ong, and P. S. Tan, Cognizant multitasking in multiobjective multifactorial evolution: MO-MFEA-II, IEEE Transactions on Cybernetics, 2021, 51(4): 1784-1796](https://doi.org/10.1109/TCYB.2020.2981733).

The paper learns pairwise random mating probabilities online. The supplied data extraction slices every task to the dimension of the first. We retain the full normalized genome and compare each pair over its common dimensions. Log densities, a variance floor and stable mixture sums avoid underflow when dimensions grow.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/momfeaii.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_momfeaii.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_momfeaii.py) · [Catalogue](index.md)
