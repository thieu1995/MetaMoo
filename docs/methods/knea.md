# KnEA

**Prefer knees of each nondominated front within adaptive neighborhoods.** A knee is a local trade-off with high signed distance from the plane through extreme points. `rate` controls the target fraction of knees. The Boolean array `knees` indexes the final population.

## Example

Run `python examples/algorithms/exam_knea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import KnEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Try rate=0.5 to target roughly half the front as knees. These candidates can help narrow a
    # decision maker's shortlist.
    model = KnEA(epoch=5, pop_size=24, seed=42, rate=0.5)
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

[X. Zhang, Y. Tian, and Y. Jin, A knee point-driven evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(6): 761-776](https://doi.org/10.1109/TEVC.2014.2378512).

The MATLAB tournament uses fixed 3–2–1 weights. Equations 1–3 instead weight neighbors by inverse deviation from their mean distance. This port uses the equations with a zero-deviation limit, pairwise dominance and the paper's initial radius and ratio. A greedy neighborhood keeps its best representative even if it is the last candidate. Least squares handles singular extreme matrices.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/knea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_knea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_knea.py) · [Catalogue](index.md)
