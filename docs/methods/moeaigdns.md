# MOEA-IGD-NS

**Truncate the splitting front by enhanced IGD against a diverse archive.** Random mating supplies children. A bounded nondominated reference set includes objective extremes and angularly separated neighbors. `references` stores the cost matrix used for the most recent selection.

## Example

Run `python examples/algorithms/exam_moeaigdns.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MOEAIGDNS
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use a larger pop_size to increase both survivor count and reference capacity. The reference
    # set can hold five points per survivor.
    model = MOEAIGDNS(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, X. Zhang, R. Cheng, and Y. Jin, A multi-objective evolutionary algorithm based on an enhanced inverted generational distance metric, Proceedings of the IEEE Congress on Evolutionary Computation, 2016, 5222-5229](https://doi.org/10.1109/CEC.2016.7748352).

The 2016 algorithm uses the nondominated archive itself as the distance target. The supplied deletion loop subtracts the distance of a newly assigned point. Here the replacement distance increases the indicator, and the additional penalty disappears once for each new contributor. AR-MOEA shares this corrected deletion calculation but projects targets onto rays. MetaMoo uses constraint-aware sorting and collapses identical reference costs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeaigdns.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeaigdns.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeaigdns.py) · [Catalogue](index.md)
