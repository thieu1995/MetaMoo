# MSEA

**Switch steady-state selection between convergence, spacing and joint improvement.** MSEA changes stages within a generation according to Pareto ranks and neighbor spacing. `stage_counts` counts trials launched in each of the three stages. A generation makes N sequential trials.

## Example

Run `python examples/algorithms/exam_msea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MSEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Use pop_size >= 3 for two-neighbor spacing. More epochs give the population time to enter the
    # diversity stages.
    model = MSEA(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, C. He, R. Cheng, and X. Zhang, A multi-stage evolutionary algorithm for better diversity preservation in multi-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2021, 51(9): 5880-5894](https://doi.org/10.1109/TSMC.2019.2956288).

The supplied incremental rank routine uses weak comparisons even for duplicates. MetaMoo recomputes constrained fronts after each accepted trial and explicitly skips equal cost and violation pairs. This retains the stage transitions and replacement tests at a higher sorting cost. Normalization stays fixed within the generation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/msea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_msea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_msea.py) · [Catalogue](index.md)
