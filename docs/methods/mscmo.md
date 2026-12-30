# MSCMO

**Introduce complex constraints according to observed feasibility rates.** After the normalized objective means stabilize, restart and add the least frequently satisfied constraint first. Active violation initially acts as an objective. The final phase enforces feasibility first. Increase `window` for long runs.

## Example

Run `python examples/algorithms/exam_mscmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MSCMO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The example shortens the default 100-generation window so you can inspect model.priority and
    # model.count in a short run.
    model = MSCMO(epoch=12, pop_size=16, seed=42, window=2, threshold=0.25)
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

[H. Ma, H. Wei, Y. Tian, R. Cheng, and X. Zhang, A multi-stage evolutionary algorithm for multi-objective optimization with complex constraints, Information Sciences, 2021, 560: 68-91](https://doi.org/10.1016/j.ins.2021.01.029).

Ma et al. rank constraints by estimated difficulty. The supplied implementation can remain at zero active constraints when the hardest one is already satisfied and can divide by zero on flat columns. We always activate the first available constraint after restarting, normalize safely and fill a short feasible archive by directional occupancy.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mscmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mscmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mscmo.py) · [Catalogue](index.md)
