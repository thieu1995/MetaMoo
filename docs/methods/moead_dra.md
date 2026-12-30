# MOEA-D-DRA

**Dynamic resource allocation by relative scalar improvement.** Every epoch contains five subgenerations. Each visits the directions nearest the coordinate axes plus ten-way utility tournament winners, for max(floor(N/5), number of distinct axis representatives) evaluations per subgeneration. Set `utility_period` in subgenerations (default 50). Inspect `utility` and `visits` after solving.

## Example

Run `python examples/algorithms/exam_moead_dra.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDRA, FloatVar, Problem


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

    # Utility tournaments direct extra evaluations toward subproblems that are still improving.
    model = MOEADDRA(epoch=12, pop_size=30, seed=42)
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

[Q. Zhang, W. Liu, and H. Li, The performance of a new version of MOEA/D on CEC09 unconstrained MOP test instances, Proceedings of the IEEE Congress on Evolutionary Computation, 2009, 203-208](https://doi.org/10.1109/CEC.2009.4982949).

The CEC 2009 procedure reserves extreme directions and redistributes effort according to recent improvement. MATLAB groups five batches and triggers updates from a rounded evaluation count. Here an explicit subgeneration clock avoids skipped or repeated refreshes for small N. The update protects zero baselines and bounds utility below by zero. Sampling for a batch excludes already selected indices. The differential variation follows [MOEA/D-DE](moead_de.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_dra.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_dra.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_dra.py) · [Catalogue](index.md)
