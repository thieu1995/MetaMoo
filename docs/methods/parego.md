# ParEGO

**Search for expected improvement under random augmented Chebyshev weights.** After `initial` Latin hypercube evaluations (default 11D−1), each epoch adds one expensive point. `pop_size` controls both the direction count and acquisition search width, `inner` controls the number of genetic updates. `rho` augments the scalarization by a weighted sum. The working population contains all true observations.

## Example

Run `python examples/algorithms/exam_parego.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, ParEGO, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Begin with 16 measured designs. Eight surrogate iterations propose one new measurement.
    model = ParEGO(epoch=4, pop_size=24, seed=42, initial=16, inner=8)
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

[J. Knowles, ParEGO: A hybrid algorithm with on-line landscape approximation for expensive multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2006, 10(1): 50-66](https://doi.org/10.1109/TEVC.2005.851274).

The original paper and the [authors’ budget study](https://whitehorseradar.co.uk/PublicationsUPDAT/conf_2005_EMO_budget.pdf#page=7) describe maximizing expected improvement and mixing elite with random observations above the training cap. The MATLAB code keeps only elite points and also deletes equal scalar responses at different locations. We sample half at random and merge only coincident inputs. The surrogate uses the shared isotropic Gaussian model. Zero predictive variance gives deterministic improvement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/parego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_parego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_parego.py) · [Catalogue](index.md)
