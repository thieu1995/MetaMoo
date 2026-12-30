# MOEA-D-DAE

**Detect constrained stagnation and temporarily relax penalties.** `phase` moves from detection to escape and then recovery. In escape, the primary population optimizes the objectives and a temporary population prioritizes violation reduction. `check_period` sets the measurement interval. `feasible_archive` contains only feasible nondominated solutions. Until one exists, `best_front` shows the least-violating population front.

## Example

Run `python examples/algorithms/exam_moead_dae.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDAE, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Check for stagnation every three steps. Inspect the phase attribute to see the response.
    model = MOEADDAE(epoch=9, pop_size=30, seed=42, check_period=3)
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

[Q. Zhu, Q. Zhang, and Q. Lin, A constrained multi-objective evolutionary algorithm with detect-and-escape strategy, IEEE Transactions on Evolutionary Computation, 2020, 24(5): 938-947](https://doi.org/10.1109/TEVC.2020.2981949).

The article abstract confirms the feasibility and violation-change triggers. Penalty mixing, thresholds and a temporary population follow the supplied implementation. The strict MATLAB test excludes zero change, so exact stagnation cannot end escape. We include zero, ensure nonnegative decay and compare both candidates to the same epsilon. A simultaneous zero penalty and objective scale is guarded. The three-or-more objective archive uses the mean third-neighbor niche radius.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dae.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dae.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dae.py) · [Catalogue](index.md)
