# e-MOEA

**Evolve a steady-state population alongside an epsilon-box archive.** `epsilon` sets a positive box width per objective or one width for all. The population supplies a Pareto tournament winner and the archive supplies a random parent. Each epoch performs `pop_size` immediate updates. `best_front` can grow beyond the population budget.

## Example

Run `python examples/algorithms/exam_epsilonmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EpsilonMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # The two box widths apply to f1 and f2 separately. They control archive resolution.
    model = EpsilonMOEA(epoch=5, pop_size=24, seed=42, epsilon=[0.04, 0.06])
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

[K. Deb, M. Mohan, and S. Mishra, Towards a quick computation of well-spread Pareto-optimal solutions, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2003, 222-236](https://doi.org/10.1007/3-540-36970-8_16).

The publication uses epsilon dominance to maintain spread. In the MATLAB update a weakly dominating box blocks entry into the same-box branch, while a child dominated by a different box can still be appended. We separate strict box dominance, equality and incomparability. The grid origin is fixed at the initial ideal, and the nearer solution to each box’s lower corner wins. Constraint violation takes priority.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/epsilonmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_epsilonmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_epsilonmoea.py) · [Catalogue](index.md)
