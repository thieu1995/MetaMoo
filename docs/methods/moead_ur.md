# MOEA-D-UR

**Adjust weights when progress stalls and refine clusters of solutions.** The `start` and `finish` fractions bound monitoring. The spreading index sets the interval and tolerance, which can also be specified with `interval` and `tolerance`. After a triggered update, each of up to `groups` clusters with three distinct members performs one local generation. These extra evaluations count towards `nfe_counter`.

## Example

Run `python examples/algorithms/exam_moead_ur.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADUR, FloatVar, Problem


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

    # Monitor progress every two updates. Search 200 candidate directions during refinement.
    model = MOEADUR(epoch=8, pop_size=24, seed=42, groups=3, interval=2, candidates=200)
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

[L. R. de Farias, A. F. Araujo, A decomposition-based many-objective evolutionary algorithm updating weights when required, Swarm and Evolutionary Computation, 2022, 68: 100980](https://www.sciencedirect.com/science/article/abs/pii/S2210650221001425).

The accessible publisher summary describes improvement-triggered updates and objective space division. The fitted polynomials, column normalization and shifted reciprocal weights come from the MATLAB implementation. It tests exact equality of a variable evaluation count with a start generation, which can leave the schedule undefined. MetaMoo tracks sweeps separately, bounds group count by distinct points, and refreshes the baseline after local search.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_ur.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_ur.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_ur.py) · [Catalogue](index.md)
