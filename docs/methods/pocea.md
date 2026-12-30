# POCEA

**Generate paired offspring from reference-vector neighborhoods.** `k` specifies the local candidate count. Each of max(1, floor(N/k)) mating directions produces two children, a perturbed winner and a moving loser. The number of survivors can shrink to one per occupied direction. `velocity` remains aligned with the survivors. This example uses 100 continuous decisions.

## Example

Run `python examples/algorithms/exam_pocea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import POCEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate 100 bounded resources. The mean allocation must be at most 0.5.
    task = Problem(
        FloatVar(np.zeros(100), np.ones(100)),
        objectives=lambda x: (np.mean(x**2), np.mean((1 - x) ** 2)),
        constraints=lambda x: [np.mean(x) - 0.5],
    )

    # Each direction considers five nearby candidates and produces a winner and a loser trial.
    model = POCEA(epoch=10, pop_size=30, k=5, seed=42)
    return task, model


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

[C. He, R. Cheng, Y. Tian, X. Zhang, K. C. Tan and Y. Jin, Paired Offspring Generation for Constrained Large-Scale Multiobjective Optimization, IEEE Transactions on Evolutionary Computation 25(3), 2021, 448–462](https://doi.org/10.1109/TEVC.2020.3047835).

The authors describe a small set of reference neighborhoods and pairwise parent selection. The competition, velocity step and angle-penalized survival use the MATLAB mechanics. Its linear indexing reads angles from the first column in every region and can draw the same candidate twice. Python uses the actual region column, samples two distinct candidates if possible, and computes the exact feasible ratio. Objective spans of zero use unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pocea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pocea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pocea.py) · [Catalogue](index.md)
