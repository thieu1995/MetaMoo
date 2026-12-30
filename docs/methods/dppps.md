# DP-PPS

**Run the supplied DPPPS configuration of TriP.** `DPPPS` is a compatibility name for [TriP](trip.md). Both imports refer to the same Python class. Count these names once when assembling benchmark tables.

## Example

Run `python examples/algorithms/exam_dppps.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DPPPS, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # DPPPS is the TriP class under the name used by the supplied folder. Use the same seed and
    # settings to reproduce a TriP run.
    model = DPPPS(epoch=8, pop_size=16, seed=42, delta=0.75, max_replacements=1)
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

[F. Ming, W. Gong, L. Wang, and C. Lu, A tri-population based co-evolutionary framework for constrained multi-objective optimization problems, Swarm and Evolutionary Computation, 2022, 70: 101055](https://doi.org/10.1016/j.swevo.2022.101055).

Both folders cite the same article by Ming et al. Comparing all five MATLAB files after removing comments, spaces and the class name gives identical executable statements. The shared implementation preserves that equivalence. This observation concerns the supplied versions only.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dppps.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dppps.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dppps.py) · [Catalogue](index.md)
