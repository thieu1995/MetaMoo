# CCGDE3

**Cooperate across two randomly partitioned variable groups using GDE3.** Each group contains ceil(0.8 × N) full solutions. Only its own coordinate block evolves directly. The remaining variables come from nondominated partners in the other group. Use at least two real decision variables.

## Example

Run `python examples/algorithms/exam_ccgde3.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CCGDE3, FloatVar, Problem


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

    # With 24 requested survivors each group contains 20 designs. Each epoch evaluates 40 trials.
    # Inspect solver.blocks to see the seeded partition.
    model = CCGDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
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

[L. M. Antonio and C. A. Coello Coello, Use of cooperative coevolution for solving large scale multiobjective optimization problems, Proceedings of the IEEE Congress on Evolutionary Computation, 2013, 2758-2765](https://doi.org/10.1109/CEC.2013.6557903).

The supplied second group reads its updated values from Population1 instead of Population2. Each Python group retains its own survivors, and both draw collaborators from a frozen snapshot before either group changes. GDE3 handles pairwise competition and iterative truncation. NSGA-II crowding selects the combined population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ccgde3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ccgde3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ccgde3.py) · [Catalogue](index.md)
