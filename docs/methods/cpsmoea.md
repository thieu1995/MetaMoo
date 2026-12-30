# CPS-MOEA

**Preselect differential trials using nearest-neighbour classification.** `candidates` controls how many designs compete per parent. The classifier votes using two training archives. Only one trial per parent reaches the objective function, regardless of the number of candidates.

## Example

Run `python examples/algorithms/exam_cpsmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CPSMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Three trials compete for each evaluation. Increase candidates to spend more effort on
    # prediction at the same evaluation budget.
    model = CPSMOEA(epoch=5, pop_size=24, seed=42, candidates=3)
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

[J. Zhang, A. Zhou, and G. Zhang, A classification and Pareto domination based multiobjective evolutionary algorithm, Proceedings of the IEEE Congress on Evolutionary Computation, 2015, 2883-2890](https://doi.org/10.1109/CEC.2015.7257247).

The two labelled populations, five-neighbour vote and differential preselection agree with the classification and Pareto-dominance scheme. The supplied classifier persists between calls and assumes five training points. Here labels belong to one solver run and the vote is capped for small archives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/cpsmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_cpsmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_cpsmoea.py) · [Catalogue](index.md)
