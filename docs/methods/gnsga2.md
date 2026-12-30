# g-NSGA-II

**Prioritize solutions Pareto-comparable to an aspiration point.** Supply `point` in the same units and direction as the raw objective values. A candidate that meets every aspiration or misses every aspiration enters the preferred group. Pareto rank and crowding order each group. `best_front` reports the ordinary nondominated survivors.

## Example

Run `python examples/algorithms/exam_gnsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import GNSGA2, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # The two aspiration levels are in objective units. They define the preferred region.
    model = GNSGA2(epoch=5, pop_size=24, seed=42, point=[0.4, 0.7])
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select the closest available design to a desired size and distortion.
    target = np.array([0.4, 0.7])
    plan = min(front, key=lambda a: np.linalg.norm(a.objectives - target))
    print("Detail per layer", plan.solution.round(2))
    print("Size and distortion", plan.objectives)
```

## Reference and implementation review

[J. Molina, L. V. Santana, A .G. Hernandez-Diaz, C. A. Coello Coello, and R. Caballero, g-dominance: Reference point based dominance for multiobjective metaheuristics, European Journal of Operational Research, 2009, 197(2): 685-692](https://doi.org/10.1016/j.ejor.2008.07.015).

The paper defines a preference class from comparison with a reference point. MATLAB adds a fixed 10¹⁰ penalty to the other group. We order the groups directly so preference works at large scales without loss of precision. Feasibility takes precedence. Internal costs and the supplied point both respect maximization flags.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/gnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_gnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_gnsga2.py) · [Catalogue](index.md)
