# AGE-MOEA

**Estimate the front exponent from the point nearest the diagonal.** AGE-MOEA protects axis extremes and ranks other first-front solutions by their two nearest Lp distances to previously selected points divided by their radius. Subsequent fronts use inverse radius. The separate `AGEMOEA2` solver changes both the exponent estimator and distance.

## Example

Run `python examples/algorithms/exam_agemoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import AGEMOEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # The solution closest to the diagonal sets the Lp exponent for the diversity calculation.
    model = AGEMOEA(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
```

## Reference and implementation review

[A. Panichella, An adaptive evolutionary algorithm based on non-euclidean geometry for many-objective optimization, Proceedings of the Genetic and Evolutionary Computation Conference, 2019, 595-603](https://doi.org/10.1145/3321707.3321839).

The paper and MATLAB both use the diagonal projection of a central point. MATLAB divides lower fronts by intercepts before subtracting an unscaled ideal. We translate first and apply the same scale to every front. The shared geometry helper uses distinct axis extremes, full precision, a linear fallback and an exponent cap of 20 for numerical stability.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/agemoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_agemoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_agemoea.py) · [Catalogue](index.md)
