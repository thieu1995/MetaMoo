# SparseEA

**Learn which variables to activate using one-coordinate probes.** Real intervals must contain zero. Binary variables are also supported. Each solution has a latent value vector and a binary mask. Initialization evaluates `pop_size` designs plus five probes per dimension for real or mixed data and one for binary data by default. `probes` overrides the number of rounds.

## Example

Run `python examples/algorithms/exam_sparseea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, SparseEA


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

    # Probe each dimension twice before evolving the activity masks and latent values.
    model = SparseEA(epoch=5, pop_size=24, seed=42, probes=2)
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

[Y. Tian, X. Zhang, C. Wang, and Y. Jin, An evolutionary algorithm for large-scale sparse multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2020, 24(2): 380-393](https://doi.org/10.1109/TEVC.2019.2918140).

The original method couples variable fitness and sparse masks. The MATLAB code retains dense latent rows for all probes. We evaluate probes in blocks and sample unused coordinates only for survivors. Feature ranks use constraint-aware sorting. As in the snapshot, better variables tend to enter the mask and worse ones tend to leave. If there are too few unique objective rows, we retain some repeats to fill the population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sparseea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sparseea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sparseea.py) · [Catalogue](index.md)
