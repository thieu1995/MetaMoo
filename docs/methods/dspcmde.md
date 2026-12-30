# DSPCMDE

**Blend constrained and unconstrained ranks on a cosine schedule.** Two differential strategies create candidates. Rank and crowding order them twice, with and without feasibility constraints. The weight on pure objective ranking falls to zero at the last selection.

## Example

Run `python examples/algorithms/exam_dspcmde.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DSPCMDE, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use at least four individuals so that each target has three different donors. Check
    # model.preference for the current objective-only weight.
    model = DSPCMDE(epoch=8, pop_size=16, seed=42)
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

[K. Yu, J. Liang, B. Qu, Y. Luo, and C. Yue, Dynamic selection preference-assisted constrained multiobjective differential evolution, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(5): 2954-2965](https://doi.org/10.1109/TSMC.2021.3061698).

The two rankings and dynamic preference follow Yu et al. In one supplied mutation branch the second donor remains in the candidate list when the third is drawn. We exclude the target and sample three distinct donors without replacement. At least one mutant coordinate enters binomial crossover.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dspcmde.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dspcmde.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dspcmde.py) · [Catalogue](index.md)
