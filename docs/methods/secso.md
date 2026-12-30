# S-ECSO

**Promote sparse decisions before competitions among three sub-swarms.** Use at least three particles. The soft threshold decays from `high` to `low` times each variable range. One loser learns from the winner, the other from local and global guides. Local search also evaluates a one-coordinate perturbation of each distinct elite.

## Example

Run `python examples/algorithms/exam_secso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SECSO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Two halls each have 31 candidate sensors. The first few locations in each
    # hall have the best coverage. A zero setting leaves a sensor switched off.
    strength = np.geomspace(1.0, 0.001, 31)

    def objectives(x):
        halls = x.reshape(2, -1)
        loss = (1 - halls) ** 2 @ strength / strength.sum()
        return x.mean(), loss[0], loss[1]

    n = 2 * len(strength)
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="power"), objectives=objectives)

    # Decrease the soft threshold from 35% of each variable range to zero.
    model = SECSO(epoch=5, pop_size=24, seed=42, high=0.35, low=0)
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

[X. Wang, K. Zhang, J. Wang, and Y. Jin, An enhanced competitive swarm optimizer with strongly convex sparse operator for large-scale multi-objective optimization, IEEE Transactions on Evolutionary Computation, 2022, 26(5): 859-871](https://doi.org/10.1109/TEVC.2021.3111209).

The article proposes a strongly convex sparsity step and enhanced competition. We follow the supplied thresholding, rank-based acceptance and three-way grouping. The MATLAB split can leave the second group one particle short when N is divisible by three. We balance the groups and let unpaired particles sit out a round. Repairs honor nonzero lower bounds, evaluation counts include probes and the last competition contributes to the reported archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/secso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_secso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_secso.py) · [Catalogue](index.md)
