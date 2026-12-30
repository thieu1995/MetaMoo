# LMOEA-DS

**Sample guides from both bounds before two rounds of reproduction.** `centers` selects clustered directions in addition to the coordinate axes. Draw `samples` distances along each ray from each bound. Nondominated guides enter the first crossover round. The second uses only survivors. Sparse direction coverage triggers Pareto selection.

## Example

Run `python examples/algorithms/exam_lmoeads.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import LMOEADS
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # With two objectives and three centers, four samples from each end cost 40 guide evaluations
    # per epoch.
    model = LMOEADS(epoch=5, pop_size=24, seed=42, centers=3, samples=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[S. Qin, C. Sun, Y. Jin, Y. Tan, and J. Fieldsend, Large-scale evolutionary multi-objective optimization assisted by directed sampling, IEEE Transactions on Evolutionary Computation, 2021, 25(4): 724-738](https://doi.org/10.1109/TEVC.2021.3063606).

Qin et al. use directed sampling and two stages of reproduction. We retain the two-thirds occupancy switch, one winner per occupied region in decomposition mode and duplicate filtering before each offspring evaluation. Zero-length rays remain at their bound. Both passes use the library's bounded crossover and mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lmoeads.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lmoeads.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lmoeads.py) · [Catalogue](index.md)
