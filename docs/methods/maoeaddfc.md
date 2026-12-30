# MaOEA-DDFC

**Combine directional diversity with favorable convergence.** Mating uses dominance followed by favorable convergence. During survival, `neighbors` specifies the density neighborhood on the simplex and `shortlist` limits the candidates in each inverse-fitness draw.

## Example

Run `python examples/algorithms/exam_maoeaddfc.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MaOEADDFC, Problem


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

    # Try shortlist=1 to always fill the sparsest direction. Larger lists give convergence more
    # influence.
    model = MaOEADDFC(epoch=5, pop_size=24, seed=42, neighbors=5, shortlist=3)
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

[J. Cheng, G. G. Yen, and G. Zhang, A many-objective evolutionary algorithm with enhanced mating and environmental selections, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 592-605](https://doi.org/10.1109/TEVC.2015.2424921).

The MATLAB boundary test compares already shifted coordinates to the original ideal. This can divide by zero on translated problems. Python evaluates the equivalent reciprocal sum with an explicit boundary limit. It preserves the inverse-weight lottery and uses a guarded intercept fit for singular fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/maoeaddfc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_maoeaddfc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_maoeaddfc.py) · [Catalogue](index.md)
