# C-MOEA-D

**Feasibility-first decomposition with PBI for feasible pairs.** Pass signed residuals to `Problem(constraints=...)`. Total violation sums positive parts. Rescale residuals if units differ. A feasible child replaces an infeasible incumbent even when its objectives are worse. Only feasible pairs use `aggregation` (default PBI with `theta=5`). Each child can replace `max_replacements` neighbors, default ceil(N/100). One sweep evaluates N children.

## Example

Run `python examples/algorithms/exam_cmoead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOEAD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # The PBI penalty of 5 discourages displacement perpendicular to each weight vector.
    model = CMOEAD(epoch=6, pop_size=28, seed=42, theta=5, delta=0.9)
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

[H. Jain and K. Deb, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part II: Handling constraints and extending to an adaptive approach, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 602-622](https://www.egr.msu.edu/~kdeb/papers/k2012010.pdf).

Section IV of Jain and Deb compares two infeasible points strictly by violation. The MATLAB Boolean expression also allows PBI to break equal positive violations. Here an equal-violation infeasible incumbent stays. For feasible pairs we require a strict scalar improvement. The PBI calculation uses the stable projected residual from [MOEA/D](moead.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmoead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmoead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmoead.py) · [Catalogue](index.md)
