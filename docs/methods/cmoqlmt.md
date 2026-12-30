# CMOQLMT

**Choose an auxiliary constrained search by Q-learning.** `learning` sets the fraction of epochs in which all three helpers evolve. Later only the selected task runs. Row and column indices of `q` refer to regional relaxation, unconstrained search and indicator selection, respectively.

## Example

Run `python examples/algorithms/exam_cmoqlmt.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOQLMT, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The three helpers have different evaluation costs. Inspect model.q and model.actions to see
    # which transfers survived.
    model = CMOQLMT(epoch=8, pop_size=16, seed=42, learning=0.5)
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

[F. Ming, W. Gong, and L. Gao, Adaptive auxiliary task selection for multitasking-assisted constrained multi-objective optimization [feature], IEEE Computational Intelligence Magazine, 2023, 18(2): 18-30](https://doi.org/10.1109/MCI.2023.3245719).

Ming et al. use the fraction of accepted transferred solutions as the reward. We track candidate positions in the main selector so identical designs from different tasks remain attributable. The source repeats operator code across actions. Here shared ICMA and TriP operators evolve the indicator and regional tasks, with an epoch-based learning cutoff.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmoqlmt.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmoqlmt.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmoqlmt.py) · [Catalogue](index.md)
