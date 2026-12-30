# SparseEA2

**Link ordered group mutation to sparse mask updates.** `groups` partitions each offspring’s coordinates by value after crossover. One group receives a shared polynomial mutation draw. The mask mutation tournament is restricted to that same group. SparseEA’s one-coordinate initialization is shared.

## Example

Run `python examples/algorithms/exam_sparseea2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, SparseEA2


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Two halls each have 25 candidate sensors. The first few locations in each
    # hall have the best coverage. A zero setting leaves a sensor switched off.
    strength = np.geomspace(1.0, 0.001, 25)

    def objectives(x):
        halls = x.reshape(2, -1)
        loss = (1 - halls) ** 2 @ strength / strength.sum()
        return x.mean(), loss[0], loss[1]

    n = 2 * len(strength)
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="power"), objectives=objectives)

    # Probe twice per variable. Mutation changes values and masks within one of four groups.
    model = SparseEA2(epoch=5, pop_size=24, seed=42, groups=4, probes=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Each hall has a separate coverage loss. Inspect the power needed at active sites.
    plan = min(front, key=lambda a: max(a.objectives))
    halls = plan.solution.reshape(2, -1)
    print("Active sensors per hall", np.count_nonzero(halls, axis=1))
    print("Power and coverage losses", plan.objectives)
```

## Reference and implementation review

[Y. Zhang, Y. Tian, and X. Zhang, Improved SparseEA for sparse large-scale multi-objective optimization problems, Complex & Intelligent Systems, 2021](https://doi.org/10.1007/s40747-021-00553-0).

The article’s Figure 4 and the MATLAB grouped operator align on the ordering, shared random variate and restriction of the mask tournament. We limit the group count to the dimension so short vectors do not acquire empty groups. On binary-only inputs we preserve the supplied crossover-only mask variation and skip real mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sparseea2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sparseea2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sparseea2.py) · [Catalogue](index.md)
