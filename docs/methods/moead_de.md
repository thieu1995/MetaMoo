# MOEA-D-DE

**Differential trials with local or global bounded replacement.** For each target, select two distinct donor indices uniformly in its neighborhood with probability `delta=0.9`, otherwise in the population. Add a scaled difference (`scale=0.5`) on coordinates selected with `cr=1`. Polynomial mutation uses `eta=20` and probability 1/d by default. An accepted trial replaces at most `max_replacements=2` incumbents. One sweep costs N evaluations.

## Example

Run `python examples/algorithms/exam_moead_de.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDE, FloatVar, Problem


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

    # Allow at most two replacements per trial. Delta sets the probability of local mating.
    model = MOEADDE(epoch=5, pop_size=24, seed=42, n_neighbors=5, delta=0.9, max_replacements=2)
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

[H. Li and Q. Zhang, Multiobjective optimization problems with complicated Pareto sets, MOEA/D and NSGA-II, IEEE Transactions on Evolutionary Computation, 2009, 13(2): 284-302](https://repository.essex.ac.uk/1973/).

Li and Zhang's Steps 2.1–2.5 use the target as the DE base, add mutation, then randomly reset invalid coordinates. The MATLAB operator clips before bounded mutation. The Python default follows the paper's mutation and random reset. A supplied repairer overrides the reset, and a supplied mutator overrides polynomial perturbation. As in the snapshot the donor set can contain the target.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_de.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_de.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_de.py) · [Catalogue](index.md)
