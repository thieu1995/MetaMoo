# HypE

**Estimate shared hypervolume for mating and iterative front deletion.** The entire population shares dominated volume for tournament mating. When a front overflows, `k` is the number of excess candidates, and scores change after each deletion. The implementation uses exact 2D slabs and `samples` seeded Monte Carlo sites per estimate for higher dimensions. `ref_point` is expressed in internal minimization costs.

## Example

Run `python examples/algorithms/exam_hype.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, HypE, Problem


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

    # Use 1,024 samples for the volume estimator. More samples reduce sampling noise.
    model = HypE(epoch=5, pop_size=24, seed=42, samples=1024)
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

[J. Bader and E. Zitzler, HypE: An algorithm for fast hypervolume-based many-objective optimization, Evolutionary Computation, 2011, 19(1): 45-76](https://eckartzitzler.ch/img/publications/bz2011a.pdf).

The paper’s order-dependent coefficients agree with the supplied CalHV routine. MATLAB’s initial maximum times 1.2 can exclude all points in a negative objective. The default here adds a range-based margin at initialization and expands it when needed. A supplied reference stays fixed. Sampling is blocked to limit working memory.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/hype.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_hype.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_hype.py) · [Catalogue](index.md)
