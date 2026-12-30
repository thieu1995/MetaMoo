# IMTCMO

**Mix angular neighbours and elite differential trials in two tasks.** Each task generates `pop_size` children, half from neighbouring directions and half by attraction to one of its best-ranked parents. The main and auxiliary tasks exchange both batches for selection.

## Example

Run `python examples/algorithms/exam_imtcmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import IMTCMO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # This variant uses twice the offspring budget of MTCMO. Compare nfe_counter when adjusting
    # epoch.
    model = IMTCMO(epoch=8, pop_size=16, seed=42)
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

[K. Qiao, J. Liang, K. Yu, C. Yue, H. Lin, D. Zhang, and B. Qu, Evolutionary constrained multiobjective optimization: scalable high-dimensional constraint benchmarks and algorithm, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3281666).

The improved framework adds two differential strategies to [MTCMO](mtcmo.md). We retain the supplied discrete scale and crossover pools, cap the ten-neighbour list to exclude the base, support odd populations and update the ideal of each task separately. The relaxation follows epoch progress with two initial populations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/imtcmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_imtcmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_imtcmo.py) · [Catalogue](index.md)
