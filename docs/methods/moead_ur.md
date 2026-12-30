# MOEA-D-UR

**Adjust weights when progress stalls and refine clusters of solutions.** The `start` and `finish` fractions bound monitoring. The spreading index sets the interval and tolerance, which can also be specified with `interval` and `tolerance`. After a triggered update, each of up to `groups` clusters with three distinct members performs one local generation. These extra evaluations count towards `nfe_counter`.

## Example

Run `python examples/algorithms/exam_moead_ur.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEADUR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Monitor progress every two updates. Search 200 candidate directions during refinement.
    model = MOEADUR(epoch=8, pop_size=24, seed=42, groups=3, interval=2, candidates=200)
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

[L. R. de Farias, A. F. Araujo, A decomposition-based many-objective evolutionary algorithm updating weights when required, Swarm and Evolutionary Computation, 2022, 68: 100980](https://www.sciencedirect.com/science/article/abs/pii/S2210650221001425).

The accessible publisher summary describes improvement-triggered updates and objective space division. The fitted polynomials, column normalization and shifted reciprocal weights come from the MATLAB implementation. It tests exact equality of a variable evaluation count with a start generation, which can leave the schedule undefined. MetaMoo tracks sweeps separately, bounds group count by distinct points, and refreshes the baseline after local search.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_ur.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_ur.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_ur.py) · [Catalogue](index.md)
