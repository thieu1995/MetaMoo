# BiCo

**Approach constraint boundaries from both feasible and infeasible sides.** `pop` uses constrained ranking and nearest-neighbor truncation. `infeasible` stores nondominated infeasible points in objective space augmented with total violation. A full archive competes for the two parent roles by violation and angular diversity respectively.

## Example

Run `python examples/algorithms/exam_bico.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import BiCo, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Keep infeasible points near the boundary as a separate source of parents.
    model = BiCo(epoch=8, pop_size=25, seed=42)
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

[Z. Liu, B. Wang, and K. Tang, Handling constrained multiobjective optimization problems via bidirectional coevolution, IEEE Transactions on Cybernetics, 2022, 52(10): 10163-10176](https://bingchuanwang.github.io/files/BiC.pdf).

Algorithm 4 draws from the union before the archive fills. The snapshot instead favors high violation in the main population and later indexes a permutation as if it were a density. We follow equation 8 and the discussion after it, choosing the larger k-th angle within each population after joint normalization. This resolves the reversed inequality in line 11 of the paper’s pseudocode. Odd sizes are supported with one child per sampled pair.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bico.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bico.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bico.py) · [Catalogue](index.md)
