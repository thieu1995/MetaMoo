# CMME

**Combine constraint-aware strength, regional density and theta dominance.** Feasible or objectively nondominated parents receive priority. When the constrained first front is too small, remaining candidates compete on violation and Tchebycheff cost. When it is too large, theta ranking and regional distance control crowding.

## Example

Run `python examples/algorithms/exam_cmme.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMME, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Try tightening the sum limit to see how CMME fills open slots when few candidates are
    # feasible.
    model = CMME(epoch=5, pop_size=24, seed=42)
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

[F. Ming, W. Gong, L. Wang, and L. Gao, A constrained many-objective optimization evolutionary algorithm with enhanced mating and environmental selections, IEEE Transactions on Cybernetics, 2023, 53(8), 4934–4946](https://doi.org/10.1109/TCYB.2022.3151793).

The source evaluates the strength of each dominated infeasible candidate in a singleton population. That loses comparisons with its competitors. Here strength is calculated on the full population before applying mating priority. Repeated objective vectors remain eligible for nearest-pair removal and division by axial weights is guarded.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmme.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmme.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmme.py) · [Catalogue](index.md)
