# MOEA-D

**Neighborhood replacement with five scalarization choices.** The default `aggregation="tchebycheff"` and up to ten neighbors retain the previous MetaMoo settings. Choose `"pbi"` and `theta=5` for the MATLAB default. Other options are `"weighted_sum"`, `"normalized"` and `"inverse"`. To supply weights set `ref_dirs` to one nonnegative direction per population member. Each update evaluates N children sequentially and updates affected neighbors immediately. `best_front` reads the bounded external archive.

## Example

Run `python examples/algorithms/exam_moead.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEAD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Each weight compares six neighbors. PBI adds five times the distance from the weight line.
    model = MOEAD(epoch=5, pop_size=24, seed=42, aggregation="pbi", theta=5, n_neighbors=6)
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
```

## Reference and implementation review

[Q. Zhang and H. Li, MOEA/D: A multiobjective evolutionary algorithm based on decomposition, IEEE Transactions on Evolutionary Computation, 2007, 11(6): 712-731](https://doi.org/10.1109/TEVC.2007.892759).

Section II of Zhang and Li describes weighted sum, Tchebycheff and boundary intersection. MATLAB offers two extra Tchebycheff variants and defaults to PBI. Its cosine expression can divide by zero at the ideal point. We compute the projection and residual directly. Zero ranges use scale one. We floor Tchebycheff weights at 1e-6. MetaMoo retains N subproblems, using uniform weights in two dimensions and seeded simplex weights with axes otherwise, unless directions are supplied.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead.py) · [Catalogue](index.md)
