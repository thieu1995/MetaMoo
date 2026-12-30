# CMOEA-MS

**Switch between joint density–violation ranking and constraint priority.** Until the feasible fraction exceeds `threshold` and at least a tenth of the evaluation budget has elapsed, strength selection considers shifted density and normalized violation together. The later strategy compares violation first. Either `variation='ga'` or `'de'` evaluates N offspring per update.

## Example

Run `python examples/algorithms/exam_cmoea_ms.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOEA_MS, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use differential evolution and switch selection rules once enough candidates are feasible.
    model = CMOEA_MS(epoch=6, pop_size=28, seed=42, variation="de", threshold=0.5)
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

[Y. Tian, Y. Zhang, Y. Su, X. Zhang, K. C. Tan, and Y. Jin, Balancing objective optimization and constraint satisfaction in constrained evolutionary multi-objective optimization, IEEE Transactions on Cybernetics, 2022, 52(9): 9559-9572](https://doi.org/10.1109/TCYB.2020.3021138).

The authors describe adaptive fitness evaluation across stages. The two fitness spaces, cosine truncation and progress condition follow the MATLAB helpers. We recalculate the mode each epoch, normalize only positive residuals and keep zero-range columns finite. Crowding for truncation always uses the original costs, including in the transformed stage.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmoea_ms.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmoea_ms.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmoea_ms.py) · [Catalogue](index.md)
