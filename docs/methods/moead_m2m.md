# MOEA-D-M2M

**Solve angular subregions as cooperating multiobjective problems.** `groups` specifies the number of directions, with `ref_dirs` for custom vectors. Group sizes differ by at most one so the requested population and evaluation budget are preserved. Sparse groups sample from the full pool, while crowded groups select by rank and crowding. Continuous variation shrinks with progress.

## Example

Run `python examples/algorithms/exam_moead_m2m.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADM2M, FloatVar, Problem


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

    # Use five angular regions. Each region maintains its own multi-objective subpopulation.
    model = MOEADM2M(epoch=5, pop_size=30, seed=42, groups=5)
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

[H. Liu, F. Gu, and Q. Zhang, Decomposition of a multiobjective optimization problem into a number of simple multiobjective subproblems, IEEE Transactions on Evolutionary Computation, 2014, 18(3): 450-455](https://doi.org/10.1109/TEVC.2013.2281533).

Algorithm 1 samples mates within the same group. The snapshot draws globally with probability 0.7, which can be requested with `global_rate=0.7`. The default follows the local rule. Algorithm 2 supports random completion of undersized groups. We retain the MATLAB time-dependent genetic operator and translate negative objective columns before angular association as suggested by the paper's nonnegativity assumption.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_m2m.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_m2m.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_m2m.py) · [Catalogue](index.md)
