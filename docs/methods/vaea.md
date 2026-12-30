# VaEA

**Fill angular gaps and replace near-collinear points by better converged neighbors.** When the first Pareto front overflows, seed selection with axis extremes and low normalized sums. Each further step maximizes minimum angle to the selected set. A candidate close enough to an incumbent can replace it if its normalized sum is smaller.

## Example

Run `python examples/algorithms/exam_vaea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, VaEA


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 3
    n_queues = 4

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Select candidates that fill angular gaps, replacing close neighbors if convergence improves.
    model = VaEA(epoch=5, pop_size=24, seed=42)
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

[Y. Xiang, Y. Zhou, M. Li, and Z. Chen, A vector angle-based evolutionary algorithm for unconstrained many-objective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(1): 131-152](https://doi.org/10.1109/TEVC.2016.2587808).

The authors’ method combines vector-angle association and replacement. We use the threshold and neighborhood check in the MATLAB source. Its initial union of extremes and low-sum points can exceed N on small populations. Python caps the seed set, uses normalized coordinates consistently and locks already accepted earlier fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/vaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_vaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_vaea.py) · [Catalogue](index.md)
