# MyO-DEMR

**Restrict differential mutation per coordinate and fill a front from shifted simplex targets.** `cr` is the independent chance of applying the restricted displacement to a variable. `targets` controls the number of directions sampled in random order. The order cycles when the final front needs more slots.

## Example

Run `python examples/algorithms/exam_myodemr.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MyODEMR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use 45 simplex targets for the last front. Every differential move is limited to half of each
    # variable's range.
    model = MyODEMR(epoch=5, pop_size=24, seed=42, targets=45, cr=0.15)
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

[R. Denysiuk, L. Costa, and I. E. Santo, Many-objective optimization using differential evolution with variable-wise mutation restriction, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2013, 591-598](https://doi.org/10.1145/2463372.2463445).

The supplied code perturbs the difference vector before restriction and does not force crossover at any coordinate. MetaMoo keeps that order, uses stable nearest-available target matching, and applies constraint-aware Pareto ranks before truncation. A constant objective maps to zero during normalization.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/myodemr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_myodemr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_myodemr.py) · [Catalogue](index.md)
