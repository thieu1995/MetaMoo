# EMyO-C

**Cluster normalized objective directions and keep the nearest design to the ideal per cluster.** EMyOC uses restricted differential mutation. It splits the last admissible front into one cluster per available slot using average linkage. `cr` controls the probability of moving each coordinate.

## Example

Run `python examples/algorithms/exam_emyoc.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import EMyOC
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Try a larger cr to move more coordinates per trial. Clustering always uses the number of
    # available slots.
    model = EMyOC(epoch=5, pop_size=24, seed=42, cr=0.15)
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

[R. Denysiuk, L. Costa, and I. E. Santo, Clustering-based selection for evolutionary many-objective optimization, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2014, 538-547](https://doi.org/10.1007/978-3-319-10762-2_53).

The supplied cluster distance averages point-to-point distances but updates only one side of the matrix after merging. SciPy's symmetric average-linkage tree maintains consistent distances. Directions use the running ideal, with the origin mapped to zero. Variation is shared with MyO-DEMR.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/emyoc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_emyoc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_emyoc.py) · [Catalogue](index.md)
