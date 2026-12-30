# FLEA

**Sample large decision spaces along reference directions.** The search selects about the square root of the population as references. Gaussian steps gradually shift from differences between references to local directions obtained from neighbours in decision and objective space.

## Example

Run `python examples/algorithms/exam_flea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FLEA, FloatVar, Problem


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

    # This capacity example shows the sampling rule. Use your own vectorized Problem for larger
    # decision spaces.
    model = FLEA(epoch=5, pop_size=24, seed=42)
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

[L. Li, C. He, R. Cheng, H. Li, L. Pan, and Y. Jin, A fast sampling based evolutionary algorithm for million-dimensional multiobjective optimization, Swarm and Evolutionary Computation, 2022, 75: 101181](https://doi.org/10.1016/j.swevo.2022.101181).

The MATLAB routine has both neighbourhoods and the angle-penalized reference selection of Li et al. Rounding both local quotas upward can give a negative number of global trials. We cap their combined quota and sample exactly `pop_size` trials. The example exercises the method on a small problem and makes no million-dimensional performance claim.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/flea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_flea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_flea.py) · [Catalogue](index.md)
