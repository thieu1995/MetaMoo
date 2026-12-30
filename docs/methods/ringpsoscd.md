# MO_Ring_PSO_SCD

**Maintain personal and ring archives using crowding in two spaces.** Each particle learns from its own memory and those of its two immediate neighbors on a circular ring. `memory` caps personal archives and neighborhood capacity is three times as large. Distinct decision vectors can survive with identical objective values.

## Example

Run `python examples/algorithms/exam_ringpsoscd.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, Problem, RingPSOSCD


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

    # Store up to four points per particle and share them with the two adjacent particles.
    model = RingPSOSCD(epoch=5, pop_size=14, seed=42, memory=4)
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

[C. Yue, B. Qu, and J. Liang, A multiobjective particle swarm optimizer using ring topology for solving multimodal multiobjective problems,IEEE Transactions on Evolutionary Computation, 2018, 22(5): 805-817](https://doi.org/10.1109/TEVC.2017.2754271).

In Figure 3 the decision-space boundary receives twice its normalized nearest gap. The MATLAB helper applies the objective boundary rule to both spaces. We implement the separate rules, give constant coordinates zero contribution and deduplicate by decision vector. Following the paper’s pseudocode we rebuild neighborhoods from current personal archives after each move. This includes the final offspring, which can be missing from the snapshot’s last neighborhood output.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/ringpsoscd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_ringpsoscd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_ringpsoscd.py) · [Catalogue](index.md)
