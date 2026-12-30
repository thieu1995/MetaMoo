# SLMEA

**Cluster sparse decision masks by activation patterns.** A rolling archive of up to 100 distinct first-front outcomes records their masks. `start` controls when clustered variation begins. Its probability and group count then adapt to the nondominated success of grouped offspring. Binary and real variables must allow zero.

## Example

Run `python examples/algorithms/exam_slmea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SLMEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Two halls each have 21 candidate sensors. The first few locations in each
    # hall have the best coverage. A zero setting leaves a sensor switched off.
    strength = np.geomspace(1.0, 0.001, 21)

    def objectives(x):
        halls = x.reshape(2, -1)
        loss = (1 - halls) ** 2 @ strength / strength.sum()
        return x.mean(), loss[0], loss[1]

    n = 2 * len(strength)
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="power"), objectives=objectives)

    # Inspect model.mask to see which coordinates are active. Set start=2 here to observe grouped
    # search within five epochs.
    model = SLMEA(epoch=5, pop_size=24, seed=42, start=2, groups=6)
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

[Y. Tian, Y. Feng, X. Zhang and C. Sun, A Fast Clustering Based Evolutionary Algorithm for Super-Large-Scale Sparse Multi-Objective Optimization, IEEE/CAA Journal of Automatica Sinica, 2023, 10(4), 1048–1063](https://doi.org/10.1109/JAS.2022.105437).

The supplied implementation separates constant masks and groups mixed coordinates by their Jaccard distance to a balanced column. We follow its CPU path with vectorized reductions, preserving score-to-mask alignment. Zero unions and batches with only one variation type have explicit handling. No GPU runtime is needed.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/slmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_slmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_slmea.py) · [Catalogue](index.md)
