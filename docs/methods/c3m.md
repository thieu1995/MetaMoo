# C3M

**Process individual constraints in order of difficulty.** C3M starts without constraints, uses the relative ranks of single-constraint populations to schedule restarts, and joins the populations for the final constrained search. `switch` sets the latest fraction for the joint phase.

## Example

Run `python examples/algorithms/exam_c3m.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import C3M, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use switch=0.7 to reserve the end of the run for all constraints. Try variation='ga' to
    # replace differential variation.
    model = C3M(epoch=8, pop_size=16, seed=42, variation="de", switch=0.7)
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

[R. Sun, J. Zou, Y. Liu, S. Yang, and J. Zheng, A multi-stage algorithm for solving multi-objective optimization problems with multi-constraints, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3224600).

The stage sequence, stability test and skipping rule follow the multistage design and supplied constraint-specific populations. The source relies on exact equality with 70% of the evaluation budget. We use a threshold crossing on epoch progress, count restarts and retain only feasible designs in the intermediate archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/c3m.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_c3m.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_c3m.py) · [Catalogue](index.md)
