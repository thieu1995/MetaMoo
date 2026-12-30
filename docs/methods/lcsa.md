# LCSA

**Alternate decision-space evolution with a search over linear combinations of the population.** Use `base` to choose `nsga2`, `nsga3` or `smpso`. After `interval` ordinary generations the solver freezes the current N decisions and optimizes N coefficients in [−10, 10]. Each such block adds N × (1 + `inner`) full evaluations. `inner` defaults to 30.

## Example

Run `python examples/algorithms/exam_lcsa.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LCSA, FloatVar, Problem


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

    # Try interval=2 so the short example runs two coefficient searches. Keep the population smaller
    # than the 30 original variables.
    model = LCSA(epoch=4, pop_size=12, seed=42, base="nsga2", interval=2, inner=2)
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

[H. Zille, Large-scale Multi-objective Optimisation: New Approaches and a Classification of the State-of-the-Art, PhD Thesis, Otto von Guericke University Magdeburg, 2019](https://doi.org/10.25673/32063).

Zille describes a linear combination search. The supplied code implements separate branches for SMPSO and both NSGA variants. Python reuses the MetaMoo solvers in both spaces with a fixed basis per block. It counts a complete interval of ordinary generations before the first block, restores the original decision vectors at exchange and keeps swarm velocity state separate.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lcsa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lcsa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lcsa.py) · [Catalogue](index.md)
