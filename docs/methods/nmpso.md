# NMPSO

**Balance convergence and shifted density in a hybrid particle and genetic search.** NMPSO guides the swarm from the top tenth of a fitness-ranked archive. After the swarm update it also recombines each archived solution with a mate from the top half. `nfe_counter` includes both search stages.

## Example

Run `python examples/algorithms/exam_nmpso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import NMPSO, FloatVar, Problem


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

    # The swarm and the genetic archive both evaluate designs during each outer iteration.
    model = NMPSO(epoch=5, pop_size=16, seed=42)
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

[Q. Lin, S. Liu, Q. Zhu, C. Tang, R. Song, J. Chen, C. A. Coello Coello, K. Wong, and J. Zhang, Particle swarm optimization with a balanceable fitness estimation for many-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2018, 22(1): 32-46](https://doi.org/10.1109/TEVC.2016.2631279).

The publication identifies balanceable fitness estimation as the ranking mechanism. The eight weighting cases, randomized coefficients and extra guide-minus-memory velocity term were taken from the MATLAB algorithm description and checked structurally. Their numerical values have not been independently verified against the full article. The code avoids undefined scores at the ideal point, on constant objectives and with a singleton archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nmpso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_nmpso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_nmpso.py) · [Catalogue](index.md)
