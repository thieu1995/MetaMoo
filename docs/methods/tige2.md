# TiGE-2

**Rank proximity and crowding before trading their joint rank against constraint violation.** `epsilon` sets the initial penalty on normalized violation. `growth` multiplies it after each generation. The violation term also breaks ties within each second-stage front.

## Example

Run `python examples/algorithms/exam_tige2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Problem, TiGE2


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use growth above 1 to favor feasibility more strongly as the run progresses. Compare the
    # returned agent.cv values across runs.
    model = TiGE2(epoch=5, pop_size=24, seed=42, epsilon=0.05, growth=1.01)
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

[Y. Zhou, Z. Min, J. Wang, Z. Zhang, and J.Zhang, Tri-goal evolution framework for constrained many-objective optimization, IEEE Transactions on Systems Man and Cybernetics Systems, 2020, 50(8): 3086-3099](https://doi.org/10.1109/TSMC.2018.2858843).

This is the second tri-goal scheme. It ranks two performance estimates, then ranks the penalized result against mean normalized violation. The supplied file retains a stale penalty for parents after growth. Python applies the same coefficient to both batches and treats missing or always satisfied constraints as zero. BiGE's seeded tie handling is used for equal proximity.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/tige2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_tige2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_tige2.py) · [Catalogue](index.md)
