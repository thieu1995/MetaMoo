# ICMA

**Use a constraint-aware ratio indicator and a second mating archive.** `pop` preserves exploration and `constrained` supplies an increasing share of the parents. The archive fills by normalized violation until enough feasible points exist, then uses promising-region selection. `best_front` is taken from this archive.

## Example

Run `python examples/algorithms/exam_icma.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import ICMA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Check cv on the returned points. Until enough feasible designs exist, the secondary population
    # includes low-violation alternatives.
    model = ICMA(epoch=8, pop_size=16, seed=42)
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

[J. Yuan, H. Liu, Y. Ong, and Z. He, Indicator-based evolutionary algorithm for solving constrained multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2022, 26(2): 379-391](https://doi.org/10.1109/TEVC.2021.3089155).

The feasible and infeasible cases of the indicator, reference-zone pruning and shift towards archive mating follow Yuan et al. The implementation uses log differences and stable unit vectors to handle ties and zero directions, caps neighbourhoods for small populations and recomputes minima after deletion.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/icma.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_icma.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_icma.py) · [Catalogue](index.md)
