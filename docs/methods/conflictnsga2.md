# NSGA-II-conflict

**Cycle between global selection and objective subspaces formed by correlation conflict.** `groups` sets the number of disjoint objective subsets and `cycles` the requested number of global and partitioned phases. Each subspace selects a share of survivors and mates within its own pool. A design can represent more than one group.

## Example

Run `python examples/algorithms/exam_conflictnsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ConflictNSGA2, FloatVar, Problem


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

    # Alternate global ranking with two groups of objectives over two cycles.
    model = ConflictNSGA2(epoch=8, pop_size=24, seed=42, groups=2, cycles=2)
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

[A. L. Jaimes, C. A. Coello Coello, H. Aguirre, and K. Tanaka, Objective space partitioning using conflict information for solving many-objective problems, Information Sciences, 2014, 268: 305-327](https://doi.org/10.1016/j.ins.2014.02.002).

The article describes independent ranking and mating within subspaces. MATLAB replaces each column of the conflict matrix by a maximum and then minimizes a sorted index. That loses pairwise conflict information. Our explicit grouping rule favors mutually conflicting objectives by greedy maximin dissimilarity on the current front. We balance uneven groups, use neutral correlation for flat columns and reserve at least one global step per cycle. This grouping heuristic is an implementation choice.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/conflictnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_conflictnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_conflictnsga2.py) · [Catalogue](index.md)
