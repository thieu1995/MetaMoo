# LERD

**Evolve binary variable partitions as a second optimization problem.** `masks` partitions compete on convergence and the number of selected variables. Each mask uses `samples` probes. `inner` sets binary generations and `warmup` controls initial decomposition sweeps. Each epoch ends with approximately as many decomposition evaluations as spent on analysis and group search.

## Example

Run `python examples/algorithms/exam_lerd.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LERD, FloatVar, Problem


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

    # Use a small number of masks and one inner generation for the demo. Inspect model.masks after
    # solving to see the variable partitions.
    model = LERD(epoch=2, pop_size=12, seed=42, samples=2, partitions=3, inner=1, warmup=2)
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

[C. He, R. Cheng, L. Li, K. C. Tan, and Y. Jin, Large-scale multiobjective optimization via reformulated decision variable analysis, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3213006).

He et al. reformulate variable analysis as two-objective mask search. The supplied binary operator produces twice as many rows as its scoring loop processes. We evaluate both children, count all probes and handle empty masks. Noise is anchored to the lower bound for nonzero decision ranges. MOEA/D weights scale with the current objective range.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lerd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lerd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lerd.py) · [Catalogue](index.md)
