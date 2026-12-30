# RGA-M1-2

**Model objectives and individual constraint violations with Kriging.** `initial` sets the size of the training set. Run `inner` generations on predictions, then evaluate `batch` decisions and keep them for the next fit. The default initial design uses 11 times the decision dimension minus one.

## Example

Run `python examples/algorithms/exam_rgam12.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import RGAM12, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Each constraint gets a separate response. These settings spend 14 initial evaluations plus 3
    # batches of 3.
    model = RGAM12(epoch=3, pop_size=12, seed=42, initial=14, inner=4, batch=3)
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

[K. Deb, R. Hussein, P. C. Roy and G. Toscano-Pulido, A Taxonomy for Metamodeling Frameworks for Evolutionary Multiobjective Optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(1), 104–116](https://doi.org/10.1109/TEVC.2018.2828091).

The separate response model in the M1 framework uses one normalized positive residual per constraint. We use the local Kriging implementation in place of DACE and screen previously evaluated trials before infill. A fresh Latin sample tops up a short candidate list. The archive contains only real evaluations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rgam12.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rgam12.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rgam12.py) · [Catalogue](index.md)
