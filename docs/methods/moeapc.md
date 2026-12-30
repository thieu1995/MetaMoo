# MOEA-PC

**Assign steady-state differential evolution trials to polar grid cells.** `delta` is the probability of sampling three distinct parents from a local grid neighborhood. `neighbors` controls its size. Each epoch performs `pop_size` sequential trials. For a complete grid choose N = d raised to the power M − 1, where d is the number of bins per angle.

## Example

Run `python examples/algorithms/exam_moeapc.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEAPC
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # With three objectives, 25 slots give a 5 by 5 grid. Set delta=0 to draw donors from the entire
    # population.
    model = MOEAPC(epoch=5, pop_size=25, seed=42, delta=0.8, neighbors=8)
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

[R. Denysiuk, L. Costa, I. E. Santo, and J. C. Matos, MOEA/PC: Multiobjective evolutionary algorithm based on polar coordinates, Proceedings of the International Conference on Evolutionary Multi- Criterion Optimization, 2015, 141-155](https://doi.org/10.1007/978-3-319-15934-8_10).

The supplied MATLAB version expands the population to fill a hypergrid and recursively relocates displaced members. Python uses the same grid when complete, otherwise merges consecutive bins to preserve N without exponential allocation. Stable atan2 angles handle a zero radius and iterative displacement bounds the chain. Neighborhood size is clipped to the available population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeapc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeapc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeapc.py) · [Catalogue](index.md)
