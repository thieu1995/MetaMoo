# MPSO-D

**Combine swarm and differential moves within decomposed objective regions.** MPSO/D starts with twice the requested population. Each direction keeps a regionally nondominated particle or evaluates a new random particle when empty. Use `nfe_counter` to include these extra evaluations.

## Example

Run `python examples/algorithms/exam_mpsod.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MPSOD, FloatVar, Problem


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

    # Inspect nfe_counter to see how often the solver fills empty angular regions.
    model = MPSOD(epoch=5, pop_size=24, seed=42)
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
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[C. Dai, Y. Wang, and M. Ye, A new multi-objective particle swarm optimization algorithm based on decomposition, Information Sciences, 2015, 325: 541-557](https://doi.org/10.1016/j.ins.2015.07.018).

The article describes partitioning objective space and keeping representatives for diversity. The projection divided by the 1.2 power of distance, 90% neighborhood selection and equal PSO/DE split follow the MATLAB implementation. The original ratio is undefined at the ideal point. Here an ideal point wins its region. We include random replacements in the ideal point history and schedule inertia by epoch.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mpsod.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mpsod.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mpsod.py) · [Catalogue](index.md)
