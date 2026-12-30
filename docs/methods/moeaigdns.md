# MOEA-IGD-NS

**Truncate the splitting front by enhanced IGD against a diverse archive.** Random mating supplies children. A bounded nondominated reference set includes objective extremes and angularly separated neighbors. `references` stores the cost matrix used for the most recent selection.

## Example

Run `python examples/algorithms/exam_moeaigdns.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEAIGDNS, FloatVar, Problem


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

    # Use a larger pop_size to increase both survivor count and reference capacity. The reference
    # set can hold five points per survivor.
    model = MOEAIGDNS(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, X. Zhang, R. Cheng, and Y. Jin, A multi-objective evolutionary algorithm based on an enhanced inverted generational distance metric, Proceedings of the IEEE Congress on Evolutionary Computation, 2016, 5222-5229](https://doi.org/10.1109/CEC.2016.7748352).

The 2016 algorithm uses the nondominated archive itself as the distance target. The supplied deletion loop subtracts the distance of a newly assigned point. Here the replacement distance increases the indicator, and the additional penalty disappears once for each new contributor. AR-MOEA shares this corrected deletion calculation but projects targets onto rays. MetaMoo uses constraint-aware sorting and collapses identical reference costs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moeaigdns.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moeaigdns.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moeaigdns.py) · [Catalogue](index.md)
