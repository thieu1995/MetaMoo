# PB-RVEA

**Pareto-rank trial points by predicted convergence and novelty.** `initial` defaults to N Latin hypercube points. `inner` controls the number of surrogate generations per epoch. The number of new evaluations varies with the size of the nondominated indicator front. Inspect `evaluated` to recover all expensive observations.

## Example

Run `python examples/algorithms/exam_pbrvea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import PBRVEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Four surrogate generations precede each real batch chosen for convergence and novelty.
    model = PBRVEA(epoch=4, pop_size=18, seed=42, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Inspect a plan whose average training effort is near half of the full program.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    print("Intensity for each skill", plan.solution.round(2))
    print("Mean effort and the two team skill gaps", plan.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[Z. Song, H. Wang, and H. Xu, A framework for expensive many-objective optimization with Pareto-based bi-indicator infill sampling criterion. Memetic Computing, 2022, 14: 179-191](https://doi.org/10.1007/s12293-021-00351-8).

The published abstract confirms treating convergence and diversity as two objectives. The exact indicators are taken from the supplied implementation. It depends on an archive helper located in K-RVEA and may evaluate an existing decision again. We share that selection mechanism in Python, filter already sampled decisions and fit constant-trend Kriging on the full history. Distances use a shared normalization with zero-range safeguards.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/pbrvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_pbrvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_pbrvea.py) · [Catalogue](index.md)
