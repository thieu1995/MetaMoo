# NNIA

**Clone sparsely surrounded nondominated solutions in proportion to crowding.** `active` limits the number of antibodies used for cloning. `clones` is the nominal clone count. Each positive quota is rounded up separately, so the number of real evaluations per generation may exceed this target. The dominant population can be smaller than `pop_size`.

## Example

Run `python examples/algorithms/exam_nnia.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import NNIA, FloatVar, Problem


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

    # Clone at most eight active solutions. Rounding can push the count above 24 copies.
    model = NNIA(epoch=5, pop_size=24, seed=42, active=8, clones=24)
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

[M. Gong, L. Jiao, H. Du, and L. Bo, Multiobjective immune algorithm with nondominated neighbor-based selection, Evolutionary Computation, 2008, 16(2): 225-255](https://doi.org/10.1162/evco.2008.16.2.225).

Equation 11 and section 3.1 prescribe ceiling quotas and twice the largest interior crowding distance for boundaries. MATLAB applies this rule, with uniform weights for all-infinite crowding. We include a fallback for zero total distance as well. Each clone mates with a random active antibody, with mutation independent of fitness.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nnia.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_nnia.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_nnia.py) · [Catalogue](index.md)
