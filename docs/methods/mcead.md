# MCEA-D

**Classifier-assisted decomposition with one margin model per direction.** Each neighbor nominates a distinct elite by weighted Chebyshev distance. A support vector classifier screens up to `inner` DE trials for each direction. The first positive trial or best fallback is evaluated.

## Example

Run `python examples/algorithms/exam_mcead.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MCEAD, FloatVar, Problem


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

    # Four candidates compete for one real evaluation per direction. replacements limits how far
    # each success spreads.
    model = MCEAD(epoch=3, pop_size=14, seed=42, inner=4, replacements=2)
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
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[T. Sonoda and M. Nakata, Multiple classifiers-assisted evolutionary algorithm based on decomposition for high-dimensional multi-objective problems, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3159000).

The supplied implementation assumes at least two neighbors even when the population is small. MetaMoo sets that lower bound, handles fixed coordinates and uses its own Gaussian soft-margin solver with median kernel width. Sites are added sequentially so later directions see previous improvements.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mcead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mcead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mcead.py) · [Catalogue](index.md)
