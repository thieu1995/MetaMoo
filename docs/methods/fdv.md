# FDV

**Refine a fuzzy grid before switching to full precision.** `rate` is the fraction of the evaluation schedule that applies fuzzy rounding. `acceleration` controls how quickly extra decimal places are introduced. Supported `base` engines are `lmocso`, `cmopso`, `nsga2`, `nsga3` and `moead`.

## Example

Run `python examples/algorithms/exam_fdv.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FDV, FloatVar, Problem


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

    # Try base='lmocso' for a competitive swarm. Change rate to zero to disable rounding for all
    # offspring.
    model = FDV(epoch=5, pop_size=24, seed=42, base="nsga2", rate=0.8, acceleration=0.4)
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

[X. Yang, J. Zou, S. Yang, J. Zheng, and Y. Liu, A fuzzy decision variables framework for large-scale multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2021](https://doi.org/10.1109/TEVC.2021.3118593).

The fuzzy membership comparison in Yang et al. and the MATLAB routine chooses the nearer decimal grid boundary in normalized coordinates. We compute this directly with upward ties to avoid reciprocal singularities. A shared repair step covers all five engines, including CMOPSO whose supplied call omits the problem. The schedule uses epoch progress and MetaMoo's native engines.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/fdv.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_fdv.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_fdv.py) · [Catalogue](index.md)
