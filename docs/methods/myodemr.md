# MyO-DEMR

**Restrict differential mutation per coordinate and fill a front from shifted simplex targets.** `cr` is the independent chance of applying the restricted displacement to a variable. `targets` controls the number of directions sampled in random order. The order cycles when the final front needs more slots.

## Example

Run `python examples/algorithms/exam_myodemr.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MyODEMR, Problem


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

    # Use 45 simplex targets for the last front. Every differential move is limited to half of each
    # variable's range.
    model = MyODEMR(epoch=5, pop_size=24, seed=42, targets=45, cr=0.15)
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

[R. Denysiuk, L. Costa, and I. E. Santo, Many-objective optimization using differential evolution with variable-wise mutation restriction, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2013, 591-598](https://doi.org/10.1145/2463372.2463445).

The supplied code perturbs the difference vector before restriction and does not force crossover at any coordinate. MetaMoo keeps that order, uses stable nearest-available target matching, and applies constraint-aware Pareto ranks before truncation. A constant objective maps to zero during normalization.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/myodemr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_myodemr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_myodemr.py) · [Catalogue](index.md)
