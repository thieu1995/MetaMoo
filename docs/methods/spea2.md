# SPEA2

**Strength fitness and lexicographic archive truncation.** The mating archive is `model.pop`. The first front is `model.best_front`. Set `archive_size` to at least two to choose its capacity independently of `pop_size`. The default uses equal sizes. A larger archive fills over successive iterations. Initialization and each update evaluate `pop_size` solutions. Selection operates on objective values and assumes a box-constrained problem.

## Example

Run `python examples/algorithms/exam_spea2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SPEA2, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Use a mating archive of 16 solutions. Its size can differ from the initial population.
    model = SPEA2(epoch=5, pop_size=24, seed=42, archive_size=16)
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

[E. Zitzler, M. Laumanns, and L. Thiele, SPEA2: Improving the strength Pareto evolutionary algorithm, Proceedings of the Conference on Evolutionary Methods for Design, Optimization and Control with Applications to Industrial Problems, 2001, 95-100](https://doi.org/10.3929/ethz-a-004284029).

The original Algorithm 1 separates offspring and archive sizes. The MATLAB code specializes them to equal sizes. Its sum of dominator strengths, inverse density from the floor of the square root of the pool size, and lexicographic removal all match the report. MetaMoo supports the separate capacities and samples tournament participants with replacement. The distance diagonal is infinite, so a point never counts itself among its neighbors.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/spea2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_spea2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_spea2.py) · [Catalogue](index.md)
