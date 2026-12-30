# TriP

**Combine push–pull decomposition with two cooperating genetic populations.** Use `delta` to choose between local and global differential mating. The two auxiliary populations share offspring and blend convergence rank with regional diversity. The feasible archive also receives the constrained auxiliary survivors at the end.

## Example

Run `python examples/algorithms/exam_trip.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Problem, TriP


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The three initial populations use 3 × pop_size evaluations. Each epoch adds two batches of
    # pop_size.
    model = TriP(epoch=8, pop_size=16, seed=42, delta=0.9, window=3)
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

The three populations and overlap-dependent penalization follow Ming et al. The supplied final phase can set epsilon to zero without enabling the pull comparisons. The shared PPS engine explicitly enters pull at its cutoff. The penalty exponent is bounded for stability and schedules use generation fractions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/trip.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_trip.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_trip.py) · [Catalogue](index.md)
