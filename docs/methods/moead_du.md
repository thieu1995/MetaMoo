# MOEA-D-DU

**Distance-based replacement of a single neighboring subproblem.** The focal parent mates locally with probability `delta=0.9` or globally otherwise. The trial's normalized costs determine its `k` closest weight lines (default 5, capped at N). The nearest improving incumbent under inverse Tchebycheff is replaced. Distances are measured after translation by the ideal and scaling by fitted axis intercepts. Each generation costs N evaluations.

## Example

Run `python examples/algorithms/exam_moead_du.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDU, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 4
    n_queues = 3

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Each trial considers its four closest weight lines and replaces at most one incumbent.
    model = MOEADDU(epoch=5, pop_size=24, seed=42, k=4, delta=0.9)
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

The paper identifies distance-based allocation of the replacement neighborhood. The MATLAB program ranks by cosine of raw objectives while scoring with normalized coordinates. This can change the replacement under a change of units. We rank by perpendicular distance in the same normalized space as fitness. We keep the snapshot's first-improvement limit, estimate the scale once per sweep, and update the running ideal after each evaluation. The detailed numerical choices are adaptations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_du.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_du.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_du.py) · [Catalogue](index.md)
