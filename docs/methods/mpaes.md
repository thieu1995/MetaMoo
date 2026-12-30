# M-PAES

**Combine local Pareto archived evolution strategies with repeated recombination.** `moves` and `failures` bound the work of each local search. `trials` bounds recombination attempts per population slot. `divisions` sets the archive grid resolution. The number of evaluations varies with early stopping and rejected trials.

## Example

Run `python examples/algorithms/exam_mpaes.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MPAES, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Stop each local search after three moves or two failures. Try at most four recombinations.
    model = MPAES(epoch=3, pop_size=10, seed=42, moves=3, trials=4, failures=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select the closest available design to a desired size and distortion.
    target = np.array([0.4, 0.2])
    plan = min(front, key=lambda a: np.linalg.norm(a.objectives - target))
    print("Detail per layer", plan.solution.round(2))
    print("Size and distortion", plan.objectives)
```

## Reference and implementation review

[J. D. Knowles and D. W. Corne, M-PAES: A memetic algorithm for multiobjective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2000, 325-332](https://doi.org/10.1109/CEC.2000.870313).

Figures 1 and 2 combine a local history, a global archive and crowding tests. The MATLAB archive test uses non-strict inequalities in both directions and can miss dominance on tied coordinates. We use Pareto dominance with deduplication and recompute grid occupancies for the final archive tournament. Local moves use the configured MetaMoo mutator, which defaults to polynomial mutation on continuous problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mpaes.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mpaes.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mpaes.py) · [Catalogue](index.md)
