# SPEA-R

**Local and global strength in angular subregions.** Each parent mates with the closest of `candidates` other random members in objective space (default 20, capped at N−1). A singleton region is protected from global strength penalties. Survival takes the best member per occupied region in rounds. For three or more objectives choose `layers=k` for 1 + M k(k+3)/2 directions. By default use the smallest k covering the population. Two objectives use N uniform directions. One update costs N evaluations.

## Example

Run `python examples/algorithms/exam_spear.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SPEAR, FloatVar, Problem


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

    # Three layers of directions define regions for local and global strength comparisons.
    model = SPEAR(epoch=5, pop_size=28, seed=42, layers=3)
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

[S. Jiang and S. Yang, A strength Pareto evolutionary algorithm based on reference direction for multiobjective and many-objective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(3): 329-346](https://doi.org/10.1109/TEVC.2016.2592479).

Algorithms 2–6 of Jiang and Yang specify layered directions, range scaling, regional strength and round-based survival. The MATLAB variant uses a generic simplex lattice and first-front ranges. Its local fitness loop uses a region index as the domination matrix column for every member of that region. This makes their local raw fitness identical. Here each candidate receives the strengths of its own local dominators. We follow Algorithm 3 for combined-pool scaling and Algorithm 6 for all rounds, including the last generation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/spear.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_spear.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_spear.py) · [Catalogue](index.md)
