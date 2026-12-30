# S-CDAS

**Refine each Pareto layer using self-controlled dominance areas.** For each candidate, compare its perpendicular distance to each coordinate axis relative to the remaining distance to a point beyond that axis maximum. A smaller ratio on every axis adds one dominance vote. Lower vote counts are better. Crowding resolves ties.

## Example

Run `python examples/algorithms/exam_scdas.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SCDAS, FloatVar, Problem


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

    # Each first-front solution determines its own dominance area from the axis extremes.
    model = SCDAS(epoch=5, pop_size=24, seed=42)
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

[H. Sato, H. E. Aguirre, and K. Tanaka, Self-controlling dominance area of solutions in evolutionary many-objective optimization, Proceedings of the Asia-Pacific Conference on Simulated Evolution and Learning, 2010, 455-465](https://doi.org/10.1007/978-3-642-17298-4_49).

The publication motivates solution-specific dominance areas without a user-supplied angle. MATLAB sets the axis offset to 0.01 and uses a trigonometric projection. Expanding the sine addition formula gives a comparison of perpendicular distance divided by axial gap. We use this equivalent comparison directly and its continuous extension at axis hits. Each original front is subdivided independently.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/scdas.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_scdas.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_scdas.py) · [Catalogue](index.md)
