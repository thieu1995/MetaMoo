# LMOEA-DS

**Sample guides from both bounds before two rounds of reproduction.** `centers` selects clustered directions in addition to the coordinate axes. Draw `samples` distances along each ray from each bound. Nondominated guides enter the first crossover round. The second uses only survivors. Sparse direction coverage triggers Pareto selection.

## Example

Run `python examples/algorithms/exam_lmoeads.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LMOEADS, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Set the fraction of server capacity reserved in each of 30 time slots.
    # The profile below is illustrative. Replace it with measured peak fractions.
    demand = np.linspace(0.25, 1.0, 30)

    def objectives(x):
        shortfall = np.maximum(demand - x, 0)
        return x.mean(), np.mean(shortfall**2)

    problem = Problem(
        FloatVar([0.0] * len(demand), [1.0] * len(demand), name="reserved"), objectives=objectives
    )

    # With two objectives and three centers, four samples from each end cost 40 guide evaluations
    # per epoch.
    model = LMOEADS(epoch=5, pop_size=24, seed=42, centers=3, samples=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select a plan near 40% average capacity and inspect its remaining shortfall.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.4))
    print("Capacity in the first five slots", plan.solution[:5].round(2))
    print("Mean reservation and mean squared shortfall", plan.objectives)
```

## Reference and implementation review

[S. Qin, C. Sun, Y. Jin, Y. Tan, and J. Fieldsend, Large-scale evolutionary multi-objective optimization assisted by directed sampling, IEEE Transactions on Evolutionary Computation, 2021, 25(4): 724-738](https://doi.org/10.1109/TEVC.2021.3063606).

Qin et al. use directed sampling and two stages of reproduction. We retain the two-thirds occupancy switch, one winner per occupied region in decomposition mode and duplicate filtering before each offspring evaluation. Zero-length rays remain at their bound. Both passes use the library's bounded crossover and mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lmoeads.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lmoeads.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lmoeads.py) · [Catalogue](index.md)
