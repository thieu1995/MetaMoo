# ParEGO

**Search for expected improvement under random augmented Chebyshev weights.** After `initial` Latin hypercube evaluations (default 11D−1), each epoch adds one expensive point. `pop_size` controls both the direction count and acquisition search width, `inner` controls the number of genetic updates. `rho` augments the scalarization by a weighted sum. The working population contains all true observations.

## Example

Run `python examples/algorithms/exam_parego.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import ParEGO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=2)

    # Begin with 16 measured designs. Eight surrogate iterations propose one new measurement.
    model = ParEGO(epoch=4, pop_size=24, seed=42, initial=16, inner=8)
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

[J. Knowles, ParEGO: A hybrid algorithm with on-line landscape approximation for expensive multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2006, 10(1): 50-66](https://doi.org/10.1109/TEVC.2005.851274).

The original paper and the [authors’ budget study](https://whitehorseradar.co.uk/PublicationsUPDAT/conf_2005_EMO_budget.pdf#page=7) describe maximizing expected improvement and mixing elite with random observations above the training cap. The MATLAB code keeps only elite points and also deletes equal scalar responses at different locations. We sample half at random and merge only coincident inputs. The surrogate uses the shared isotropic Gaussian model. Zero predictive variance gives deterministic improvement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/parego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_parego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_parego.py) · [Catalogue](index.md)
