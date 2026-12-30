# MOEA-D-STM

**Match subproblems and candidate solutions using two preference orders.** Each epoch has five batches of DE offspring. Each batch covers the extreme directions and fills the remaining allocation by utility tournaments. Use at least three neighbors for the three distinct parents. The returned archive also considers unmatched offspring.

## Example

Run `python examples/algorithms/exam_moead_stm.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADSTM, FloatVar, Problem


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

    # Use five neighbors for mating. Stable matching assigns survivors to subproblems.
    model = MOEADSTM(epoch=5, pop_size=30, seed=42, n_neighbors=5)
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

[K. Li, Q. Zhang, S. Kwong, M. Li, and R. Wang, Stable matching-based selection in evolutionary multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2014, 18(6): 909-923](https://colalab.ai/publications/LiZKLW14.pdf).

The MATLAB selection agrees with equations 5–7 and Algorithm 3 on the two preference orders. It can draw three parents from a neighborhood of size two, and its utility update depends on a rounded evaluation count. MetaMoo enforces the sample size, updates utility on a subgeneration clock and resolves tied offers in queue order. Like the supplied code it defaults to inverse Tchebycheff and uses the preceding population to estimate the nadir. Zero ranges have unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_stm.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_stm.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_stm.py) · [Catalogue](index.md)
