# DEA-GNG

**Learn reference directions and local scalarization penalties with growing neural gas.** The algorithm fits a graph to nondominated observations. Local edges define angular penalties, and uniform directions fill gaps in the learned coverage. `freeze` holds references fixed for a final fraction of the run. `margin` is measured in radians.

## Example

Run `python examples/algorithms/exam_deagng.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import DEAGNG, FloatVar, Problem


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

    # Use a short freeze period to keep adapting the graph. Inspect model.graph.nodes to see the
    # learned prototypes.
    model = DEAGNG(epoch=5, pop_size=24, seed=42, freeze=0.1, margin=0.314)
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

[Y. Liu, H. Ishibuchi, N. Masuyama, and Y. Nojima, Adapting reference vectors and scalarizing functions by growing neural gas to handle irregular Pareto fronts. IEEE Transactions on Evolutionary Computation, 2020, 24(3): 439-453](https://doi.org/10.1109/TEVC.2019.2926151).

Liu et al. adapt both directions and PBI scalarization. We preserve node lifetime, error decay, component rescaling and learned penalties. The insertion interval is rounded to an integer. Constant ranges map to zero, and archive overflow uses round-robin angular coverage. Uniform directions use perpendicular distance alone.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/deagng.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_deagng.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_deagng.py) · [Catalogue](index.md)
