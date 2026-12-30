# MTCMO

**Tighten an auxiliary violation limit while solving the main task.** The main task uses feasibility-first selection. The auxiliary task treats violation as an additional objective inside a shrinking boundary. Both populations receive the same new evaluations. Inspect `boundary` and `helper` for the final auxiliary state.

## Example

Run `python examples/algorithms/exam_mtcmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MTCMO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # pop_size is the capacity of each task. The two tasks share one batch of new evaluations per
    # epoch.
    model = MTCMO(epoch=8, pop_size=16, seed=42)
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

[K. Qiao, K. Yu, B. Qu, J. Liang, H. Song, C. Yue, H. Lin, and K. C. Tan, Dynamic auxiliary task-based evolutionary multitasking for constrained multi-objective optimization, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3175065).

The threshold schedule and violation-augmented auxiliary task follow Qiao et al. We replace three duplicated MATLAB branches with a two-pass selection. A small positive exponent floor prevents a very small initial violation from causing an expanding threshold. Odd batch sizes allocate the extra evaluation to the main task.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mtcmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mtcmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mtcmo.py) · [Catalogue](index.md)
