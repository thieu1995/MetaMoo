# CAEAD

**Alternate relaxation and tightening in a constrained helper population.** The helper begins with relaxed constraints. Once it is nondominated and its total cost stabilizes, cross-population trials feed the main population while the tolerance decays. Choose `variation` as `de` or `ga`.

## Example

Run `python examples/algorithms/exam_caead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CAEAD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use decay=0.05 to remove 5% of the helper's tolerance per tightening step. Watch nfe_counter
    # because the two populations can also crossbreed.
    model = CAEAD(epoch=5, pop_size=24, seed=42, variation="de", decay=0.05)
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

[J. Zou, R. Sun, S. Yang, and J. Zheng, A dual-population algorithm based on alternative evolution and degeneration for solving constrained multi-objective optimization problems, Information Sciences, 2021, 579: 89-102](https://doi.org/10.1016/j.ins.2021.07.078).

The source's alternating stages and separate strength selections are preserved. Python uses an infinite initial tolerance in place of fixed large sentinels. The auxiliary population sees its own offspring only. The bibliography corrects the journal name and volume in the supplied header.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/caead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_caead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_caead.py) · [Catalogue](index.md)
