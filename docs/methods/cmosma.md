# CMOSMA

**Train separate decision maps for constrained and unconstrained populations.** Both populations use nearest map nodes for most matings. `neighbors` sets the neighbourhood size. The maps train only on new survivors after initialization. Each population selects from its incumbents and both offspring batches.

## Example

Run `python examples/algorithms/exam_cmosma.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOSMA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Each population makes two children per mating. The total cost includes two initial populations
    # and four batches per epoch.
    model = CMOSMA(epoch=8, pop_size=16, seed=42, neighbors=4, rate=0.7)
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

[C. He, M. Li, C. Zhang, H. Chen, P. Zhong, Z. Li, and J. Li, A self-organizing map approach for constrained multi-objective optimization problems, Complex & Intelligent Systems, 2022, 8: 5355-5375](https://doi.org/10.1007/s40747-022-00761-2).

The paired maps, randomized one-to-one association and two selection policies follow He et al. The supplied lattice is constructed by generated MATLAB statements and can inflate population size. We retain the exact capacity and derive bounded coordinates arithmetically. Each map has its own training set.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmosma.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmosma.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmosma.py) · [Catalogue](index.md)
