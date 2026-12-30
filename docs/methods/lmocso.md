# LMOCSO

**Accelerate losing particles using the change in velocity.** LMOCSO pairs particles using a random permutation. Larger nearest shifted distances win. Both the moved loser and a copy of the winner undergo polynomial mutation. The number of survivors depends on occupied directions. `ref_dirs` accepts a custom set of simplex directions.

## Example

Run `python examples/algorithms/exam_lmocso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LMOCSO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 2
    n_queues = 51

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Each loser accelerates toward its winner. Only occupied directions retain representatives.
    model = LMOCSO(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, X. Zheng, X. Zhang, and Y. Jin, Efficient large-scale multi- objective optimization based on a competitive swarm optimizer, IEEE Transactions on Cybernetics, 2020, 50(8): 3696-3708](https://doi.org/10.1109/TCYB.2019.2906383).

The paper’s two-stage learning mechanism appears in the MATLAB update as an additional velocity-difference term with the same random coefficient. We retain that dependence, the winner velocities and one nondominated representative per occupied vector. The angle penalty uses epoch progress because the number of evaluations varies. The initial filter honors feasibility and the simplex design uses the requested size.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lmocso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lmocso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lmocso.py) · [Catalogue](index.md)
