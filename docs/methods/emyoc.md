# EMyO-C

**Cluster normalized objective directions and keep the nearest design to the ideal per cluster.** EMyOC uses restricted differential mutation. It splits the last admissible front into one cluster per available slot using average linkage. `cr` controls the probability of moving each coordinate.

## Example

Run `python examples/algorithms/exam_emyoc.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import EMyOC, FloatVar, Problem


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

    # Try a larger cr to move more coordinates per trial. Clustering always uses the number of
    # available slots.
    model = EMyOC(epoch=5, pop_size=24, seed=42, cr=0.15)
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

[R. Denysiuk, L. Costa, and I. E. Santo, Clustering-based selection for evolutionary many-objective optimization, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2014, 538-547](https://doi.org/10.1007/978-3-319-10762-2_53).

The supplied cluster distance averages point-to-point distances but updates only one side of the matrix after merging. SciPy's symmetric average-linkage tree maintains consistent distances. Directions use the running ideal, with the origin mapped to zero. Variation is shared with MyO-DEMR.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/emyoc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_emyoc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_emyoc.py) · [Catalogue](index.md)
