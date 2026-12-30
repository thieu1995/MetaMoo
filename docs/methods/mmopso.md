# MMOPSO

**Alternate decomposition guides and random archive guides with genetic search.** `local_probability` is the probability of picking the minimum-PBI guide for a particle’s direction. The second search stage pairs each archive member with a mate from the less crowded half. The archive is available in `best_front`.

## Example

Run `python examples/algorithms/exam_mmopso.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MMOPSO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Use the closest decomposition guide with probability 0.7 and a random guide otherwise.
    model = MMOPSO(epoch=5, pop_size=24, seed=42, local_probability=0.7)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[Q. Lin, J. Li, Z. Du, J. Chen, and Z. Ming, A novel multi-objective particle swarm optimization with multiple search strategies, European Journal of Operational Research, 2015, 247(3): 732-744](https://doi.org/10.1016/j.ejor.2015.06.071).

The paper assigns particles to scalar subproblems and combines multiple searches. The supplied implementation samples the global guide with `size(Archive,1)`. For a row of solutions that expression always returns one. We sample all archive positions uniformly. PBI distances use an explicit perpendicular residual to avoid square roots of negative roundoff. The initial direction classification and motion coefficients follow the snapshot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mmopso.py) · [Catalogue](index.md)
