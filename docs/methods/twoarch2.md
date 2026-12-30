# Two_Arch2

**Couple an indicator archive with a Pareto archive spread by fractional distances.** `capacity` bounds the convergence archive and defaults to `pop_size`. The diversity archive retains the extrema, then adds farthest points with exponent `p` (default 1/M). Each epoch evaluates N crossover offspring and N independent mutations. `best_front` represents diversity.

## Example

Run `python examples/algorithms/exam_twoarch2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, TwoArch2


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

    # Keep 18 convergence candidates. The diversity archive has its own population-size limit.
    model = TwoArch2(epoch=5, pop_size=24, seed=42, capacity=18)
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

[H. Wang, L. Jiao, and X. Yao, Two_Arch2: An improved two-archive algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 524-541](https://doi.org/10.1109/TEVC.2014.2350987).

The paper separates convergence and diversity into two archives. The MATLAB convergence update normalizes contributions by destination column at initialization but by deleted row during removal. We retain column normalization throughout. Fractional distance comparisons omit the monotone final root. We generate exactly N children per operator, including for odd N.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/twoarch2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_twoarch2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_twoarch2.py) · [Catalogue](index.md)
