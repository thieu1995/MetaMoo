# DGEA

**Generate offspring by adaptive directional sampling.** `references` caps the number of search directions. `survival` selects the output population using `rvea`, `nsga2`, `ibea` or `spea2`. An independent working population supplies the next generation of directions.

## Example

Run `python examples/algorithms/exam_dgea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import DGEA, FloatVar, Problem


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

    # Two initial samples cost 2 × pop_size evaluations. Each active direction generates at least
    # ten offspring per generation.
    model = DGEA(epoch=5, pop_size=24, seed=42, references=4, survival="rvea")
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

[C. He, R. Cheng, and D. Yazdani, Adaptive offspring generation for evolutionary large-scale multiobjective optimization, IEEE Transactions on System, Man, and Cybernetics: Systems, 2022, 52(2): 786-798](https://doi.org/10.1109/TSMC.2020.3003926).

The source separates the working population from the returned archive and adapts Gaussian width using the projection of first-front points. Its unit-vector calculation can divide by zero if a direction ends at the starting point. Here zero vectors leave polynomial mutation active, and a singleton front has zero projected spread.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/dgea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_dgea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_dgea.py) · [Catalogue](index.md)
