# MOEA-D-URAW

**Initialize random maximin directions and adapt them by sparsity.** For continuous problems use the default DE and polynomial variation. Select `variation='ga'` for the genetic operator used in the snapshot. The initial design includes the axes and centroid when space permits. `candidates` controls the size of the normalized random pool. The last tenth of epochs keeps the weights fixed.

## Example

Run `python examples/algorithms/exam_moead_uraw.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADURAW, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 2
    n_queues = 6

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Sample 500 candidate directions before choosing weights that are far apart.
    model = MOEADURAW(epoch=5, pop_size=24, seed=42, candidates=500)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Prefer a solution that keeps both cost and the worst service deficit small.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Mean reserved capacity", plan.objectives[0])
    print("Deficit for each service", plan.objectives[1:])
    print("Queue allocations", plan.solution.round(2))
```

## Reference and implementation review

[L. R. C. Farias and A. F. R. Araujo, Many-objective evolutionary algorithm based on decomposition with random and adaptive weights. In Proceedings of the IEEE International Conference on Systems, Mans and Cybernetics, 2019](https://doi.org/10.1109/SMC.2019.8914005).

The MATLAB citation points to the 2019 follow-up. We checked Algorithm 1 and Tables 1–2 in [Farias et al., GECCO 2018](https://arxiv.org/abs/1908.05383). Those experiments use DE and k = max(2, M − 1), whereas the snapshot uses genetic crossover and M neighbors for sparsity. As in MATLAB, archive truncation removes the most crowded member, resolving an inconsistency with line 25 of the pseudocode. The adaptation interval is at least one and reciprocal weights remain finite at zeros.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_uraw.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_uraw.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_uraw.py) · [Catalogue](index.md)
