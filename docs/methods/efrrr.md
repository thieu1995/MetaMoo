# EFR-RR

**Restrict ensemble fitness ranking to the closest reference directions.** A solution competes on its `neighbors` most aligned subproblems and keeps its best position among them. Repeated ranks are resolved using seeded random draws. The intercept normalization is updated on each combined population.

## Example

Run `python examples/algorithms/exam_efrrr.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EFRRR, FloatVar, Problem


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

    # Set neighbors=1 for a single competition per solution. Larger values let each point compete on
    # several adjacent rays.
    model = EFRRR(epoch=5, pop_size=24, seed=42, neighbors=2)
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

[Y. Yuan, H. Xu, B. Wang, B. Zhang, and X. Yao, Balancing convergence and diversity in decomposition-based many-objective optimizers, IEEE Transactions on Evolutionary Computation, 2016, 20(2): 180-198](https://doi.org/10.1109/TEVC.2015.2443001).

The supplied main loop only computes mating ranks before entering the evolutionary loop. This implementation carries updated restricted ensemble ranks with the survivors, so the next tournament uses the current individuals. Positive floors on axial weights prevent zero denominators.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/efrrr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_efrrr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_efrrr.py) · [Catalogue](index.md)
