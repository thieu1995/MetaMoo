# SRA

**Stochastically rank solutions by additive epsilon and shift-based density.** At each adjacent comparison a probability `pc` chooses the convergence indicator. When `pc=None`, each epoch draws the probability uniformly between 0.4 and 0.6. The ranking stops after a sweep without swaps or N passes. Use comparable objective scales for raw epsilon differences.

## Example

Run `python examples/algorithms/exam_sra.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SRA, FloatVar, Problem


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

    # The solver randomly chooses between convergence and density at each ranking comparison.
    model = SRA(epoch=5, pop_size=24, seed=42)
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

[B. Li, K. Tang, J. Li, and X. Yao, Stochastic ranking algorithm for many-objective optimization based on multiple indicators, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 924-938](https://doi.org/10.1109/TEVC.2016.2549267).

Equation 5 explicitly restricts shifted distances to preceding indices, matching the triangular MATLAB loop. The first point therefore has infinite predecessor distance. We compute the additive indicator in the log domain to avoid overflow and preserve the raw scale. This is the baseline SRA, without the paper’s optional direction-based archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sra.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sra.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sra.py) · [Catalogue](index.md)
