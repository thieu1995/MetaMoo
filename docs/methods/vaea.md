# VaEA

**Fill angular gaps and replace near-collinear points by better converged neighbors.** When the first Pareto front overflows, seed selection with axis extremes and low normalized sums. Each further step maximizes minimum angle to the selected set. A candidate close enough to an incumbent can replace it if its normalized sum is smaller.

## Example

Run `python examples/algorithms/exam_vaea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import VaEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Select candidates that fill angular gaps, replacing close neighbors if convergence improves.
    model = VaEA(epoch=5, pop_size=24, seed=42)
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

[Y. Xiang, Y. Zhou, M. Li, and Z. Chen, A vector angle-based evolutionary algorithm for unconstrained many-objective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(1): 131-152](https://doi.org/10.1109/TEVC.2016.2587808).

The authors’ method combines vector-angle association and replacement. We use the threshold and neighborhood check in the MATLAB source. Its initial union of extremes and low-sum points can exceed N on small populations. Python caps the seed set, uses normalized coordinates consistently and locks already accepted earlier fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/vaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_vaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_vaea.py) · [Catalogue](index.md)
