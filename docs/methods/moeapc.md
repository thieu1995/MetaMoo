# MOEA-PC

**Assign steady-state differential evolution trials to polar grid cells.** `delta` is the probability of sampling three distinct parents from a local grid neighborhood. `neighbors` controls its size. Each epoch performs `pop_size` sequential trials. For a complete grid choose N = d raised to the power M − 1, where d is the number of bins per angle.

## Example

Run `python examples/algorithms/exam_moeapc.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEAPC, FloatVar, Problem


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

    # With three objectives, 25 slots give a 5 by 5 grid. Set delta=0 to draw donors from the entire
    # population.
    model = MOEAPC(epoch=5, pop_size=25, seed=42, delta=0.8, neighbors=8)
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

[R. Denysiuk, L. Costa, I. E. Santo, and J. C. Matos, MOEA/PC: Multiobjective evolutionary algorithm based on polar coordinates, Proceedings of the International Conference on Evolutionary Multi- Criterion Optimization, 2015, 141-155](https://doi.org/10.1007/978-3-319-15934-8_10).

The supplied MATLAB version expands the population to fill a hypergrid and recursively relocates displaced members. Python uses the same grid when complete, otherwise merges consecutive bins to preserve N without exponential allocation. Stable atan2 angles handle a zero radius and iterative displacement bounds the chain. Neighborhood size is clipped to the available population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moeapc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moeapc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moeapc.py) · [Catalogue](index.md)
