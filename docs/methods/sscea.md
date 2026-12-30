# SSCEA

**Vary convergence and diversity subspaces using two archives.** `samples` and `probes` control the initial variable analysis. The convergence archive grows quadratically. In early generations only convergence coordinates change. Later either subspace can supply the next batch. Each epoch evaluates one crossover and one mutation batch.

## Example

Run `python examples/algorithms/exam_sscea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SSCEA, FloatVar, Problem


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

    # The initial analysis costs samples × probes evaluations per coordinate. Compare model.distance
    # and model.positions to inspect the partition.
    model = SSCEA(epoch=5, pop_size=16, seed=42, samples=2, probes=6)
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

[G. Liu, Z. Pei, N. Liu, and Y. Tian, Subspace segmentation based co-evolutionary algorithm for balancing convergence and diversity in many-objective optimization, Swarm and Evolutionary Computation, 2023](https://doi.org/10.1016/j.swevo.2023.101410).

The supplied SSCEA code calls VariableClustering without a local definition. The matching routine in LMEA supplies the response analysis, now shared by both implementations. We retain the growing indicator archive and angular diversity selection described by Liu et al., map extreme indices back to the complete front and fall back to the other subspace when one is empty.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sscea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sscea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sscea.py) · [Catalogue](index.md)
