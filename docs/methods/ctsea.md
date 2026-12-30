# C-TSEA

**Two-stage constrained search with adaptive references.** A constraint-blind search follows the objective front while a second store retains feasible designs. At the midpoint that store becomes the mating population and constrained strength governs survival.

## Example

Run `python examples/algorithms/exam_ctsea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CTSEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use several generations so the search can switch to constraint-aware selection halfway
    # through.
    model = CTSEA(epoch=8, pop_size=16, seed=42)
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

[F. Ming, W. Gong, H. Zhen, S. Li, L. Wang, and Z. Liao, A simple two-stage evolutionary algorithm for constrained multi-objective optimization, Knowledge-Based Systems, 2021, 228: 107263](https://doi.org/10.1016/j.knosys.2021.107263).

The supplied first-stage tournament computes enhanced IGD but then reads a separate constant fitness vector. Here the actual removal deltas drive selection. We switch by generation and keep distinct individuals by identity in the feasibility store, including low-violation backups when no point is feasible.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ctsea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ctsea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ctsea.py) · [Catalogue](index.md)
