# GLMO

**Grouped and linked polynomial mutation.** Use `base` to choose NSGA-II, NSGA-III or SMPSO. Variables are grouped by position, value or a new random order per candidate. One group receives a shared mutation quantile.

## Example

Run `python examples/algorithms/exam_glmo.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import GLMO, FloatVar, Problem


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

    # Group the 30 time slots into six blocks of similar values. Switch base to 'smpso' to
    # mutate particles.
    model = GLMO(epoch=5, pop_size=24, seed=42, base="nsga2", groups=6, grouping="ordered")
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

[H. Zille, Large-scale Multi-objective Optimisation: New Approaches and a Classification of the State-of-the-Art, PhD thesis, Otto von Guericke University Magdeburg, 2019](https://doi.org/10.25673/32063).

The [grouping paper](https://ieeexplore.ieee.org/document/7850214) and thesis describe a mutation operator, so this independent implementation installs it on MetaMoo engines. The supplied variant places the entire remainder in the last group. Here balanced groups differ in size by at most one and the count is capped by dimension.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/glmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_glmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_glmo.py) · [Catalogue](index.md)
