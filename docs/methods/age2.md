# AGE-MOEA-II

**Estimate curvature by Newton iteration and approximate geodesic distances.** The closest non-extreme point to the normalized ideal determines the fitted exponent. The solver projects endpoints and their midpoint onto the fitted front. This differs from the diagonal estimate in `AGEMOEA`.

## Example

Run `python examples/algorithms/exam_age2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import AGEMOEA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # The solver fits the curvature of the first front and measures distances along that surface.
    model = AGEMOEA2(epoch=5, pop_size=24, seed=42)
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

[A. Panichella, An improved Pareto front modeling algorithm for large- scale many-objective optimization, Proceedings of the Genetic and Evolutionary Computation Conference, 2022](https://doi.org/10.1145/3512290.3528732).

The existing MetaMoo class and the [author’s artifact](https://zenodo.org/records/6462859) use Newton–Raphson and geodesic distance. The MATLAB helper projects a chord midpoint to approximate the arc. We retain that approximation, rescale rows before exponentiation to prevent underflow and guard singular fits. All fronts share normalized units. MATLAB uses raw distances on later fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/age2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_age2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_age2.py) · [Catalogue](index.md)
