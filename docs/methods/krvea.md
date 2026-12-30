# K-RVEA

**Use Kriging uncertainty and reference-vector coverage to select expensive evaluations.** For continuous bounds, an initial Latin hypercube uses `11*D-1` evaluations unless `initial` is supplied. Each epoch runs `inner` model generations and evaluates up to `mu` fresh trials. The working archive trains the next model. `evaluated` records all true solutions and `best_front` is a bounded nondominated summary.

## Example

Run `python examples/algorithms/exam_krvea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import KRVEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Start with 18 observations. Each update proposes up to three designs for true evaluation.
    model = KRVEA(epoch=3, pop_size=15, seed=42, initial=18, inner=4, mu=3)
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

[T. Chugh, Y. Jin, K. Miettinen, J. Hakanen, and K. Sindhya, A surrogate- assisted reference vector guided evolutionary algorithm for computationally expensive many-objective optimization, IEEE Transactions on Evolutionary Computation, 2018, 22(1): 129-142](https://doi.org/10.1109/TEVC.2016.2622301).

The original selection procedure compares changes in the number of inactive fixed vectors. It uses average predictive standard deviation for exploration, while the supplied code averages variances. We follow the paper and count actual insertions when shrinking the training set. The Gaussian models use a linear trend when identifiable and likelihood selection over isotropic scales instead of DACE’s continuous anisotropic fit. Duplicate training sites are merged.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/krvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_krvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_krvea.py) · [Catalogue](index.md)
