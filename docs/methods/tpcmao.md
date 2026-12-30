# TPCMaO

**Transfer feasible solutions between populations and relax a third search.** The main and unconstrained populations exchange children. When a constrained selection from the helper is mostly feasible, it transfers selected designs instead. The third population uses an adaptive epsilon limit and protects objective extremes.

## Example

Run `python examples/algorithms/exam_tpcmao.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Problem, TPCMaO


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The small constrained example exercises transfer and relaxation. Increase the objective count
    # in your own Problem to study many-objective selection.
    model = TPCMaO(epoch=8, pop_size=16, seed=42)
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

[Y. Tian, Z. Shi, Y. Zhang, L. Zhang, H. Zhang, and X. Zhang, Solving optimal power flow problems via a constrained many-objective co-evolutionary algorithm, Frontiers in Energy Research, 2023, 11: 1293193](https://doi.org/10.3389/fenrg.2023.1293193).

The power-flow study by Tian et al. introduces three cooperating searches. We implement the general optimizer and use directed shifted distances in both fitness and deletion. Epoch progress controls the epsilon schedule. The independent archive returns its nondominated feasible subset, with the primary front as fallback when no feasible point exists.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/tpcmao.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_tpcmao.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_tpcmao.py) · [Catalogue](index.md)
