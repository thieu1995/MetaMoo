# t-DEA

**Rank candidates within reference clusters using theta dominance.** Pareto sorting first limits the pool. Each candidate is then assigned to its closest reference line and ranked by projection plus `theta` times perpendicular distance. One member from each cluster enters each theta front. The splitting theta front is sampled uniformly.

## Example

Run `python examples/algorithms/exam_theta_dea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, ThetaDEA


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

    # Theta scales the penalty for perpendicular distance within each reference cluster.
    model = ThetaDEA(epoch=5, pop_size=24, seed=42, theta=5)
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

[Y. Yuan, H. Xu, B. Wang, and X. Yao, A new dominance relation-based evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(1): 16-37](https://pure-oai.bham.ac.uk/ws/files/29696727/Yuan_et_al_New_Dominance_Relation_Based_IEEE_Transactions_Evolutionary_Computation.pdf).

The normalization, extreme-axis penalty of one million and random final-front tie break agree with the authors’ algorithm. MetaMoo shares the guarded intercept fit with NSGA-III, tracks the preceding scale and uses vector projections instead of cosine division at zero. Set `ref_dirs` to specify the simplex design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/theta_dea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_theta_dea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_theta_dea.py) · [Catalogue](index.md)
