# ToP

**Start from a constrained scalar search and then diversify by Pareto rank.** While feasibility is rare or the feasible elite is still dispersed, compare differential trials by violation and then by mean objective. Switch to constrained nondominated sorting and crowding once the transition criterion holds or `cutoff` is reached.

## Example

Run `python examples/algorithms/exam_top.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Problem, ToP


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use cutoff to reserve time for diversification. model.transition records the first Pareto-
    # selection epoch.
    model = ToP(epoch=8, pop_size=16, seed=42, cutoff=0.9)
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

[Z. Liu and Y. Wang, Handling constrained multiobjective optimization problems with constraints in both the decision and objective spaces. IEEE Transactions on Evolutionary Computation, 2019, 23(5): 870-884](https://doi.org/10.1109/TEVC.2019.2894743).

The transformation and feasibility/spread test follow Liu and Wang. Both supplied DE branches have scale 0.5 and differ in whether a target or the scalar best contributes to the midpoint. We handle constant feasible objectives and empty feasible sets explicitly and make the phase transition permanent.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/top.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_top.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_top.py) · [Catalogue](index.md)
