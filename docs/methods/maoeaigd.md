# MaOEA-IGD

**Estimate extreme points and assign survivors to an IGD reference plane.** `dnpe` is the number of preliminary generations per objective. Each search starts from the initial population. The main search starts afresh and consumes `epoch` generations. With M objectives and N individuals, budget N × (2 + M × dnpe + epoch) evaluations.

## Example

Run `python examples/algorithms/exam_maoeaigd.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MaOEAIGD, Problem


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

    # Two preliminary generations per objective keep this example short. Increase dnpe to refine the
    # estimated extremes before the main search.
    model = MaOEAIGD(epoch=5, pop_size=24, seed=42, dnpe=2)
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

[Y. Sun, G. G. Yen, and Z. Yi, IGD indicator-based evolutionary algorithm for many-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2019, 23(2): 173-187](https://arxiv.org/abs/1802.08792).

The supplied code pools the extreme searches and disables its exact assignment branch. Following Algorithms 3 and 6, MetaMoo optimizes each extreme separately and uses SciPy's minimum-cost linear assignment on a uniform sample of targets. Equal costs remain eligible so rounding cannot shrink the population. The proximity distances assume objectives with a meaningful zero, as in the paper.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/maoeaigd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_maoeaigd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_maoeaigd.py) · [Catalogue](index.md)
