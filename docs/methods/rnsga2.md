# r-NSGA-II

**Refine Pareto ties by weighted distance to aspiration points.** `points` contains one or more target objective vectors in user units. Positive-sum `weights` may be shared or supplied per target. `delta` is the final indifference threshold. Each candidate keeps its best rank across targets.

## Example

Run `python examples/algorithms/exam_rnsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import RNSGA2, FloatVar, Problem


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

    # Give two aspiration points. Delta controls how close two distances can be before they tie.
    model = RNSGA2(epoch=5, pop_size=24, seed=42, points=[[0.2, 0.8], [0.8, 0.2]], delta=0.15)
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

[L. B. Said, S. Bechikh, and K. Ghedira, The r-dominance: A new dominance relation for interactive evolutionary multicriteria decision making, IEEE Transactions on Evolutionary Computation, 2010, 14(5): 801-818](https://doi.org/10.1109/TEVC.2010.2041060).

The paper orders Pareto-incomparable candidates by relative closeness. We reproduce the snapshot’s linear reduction of the threshold, front-local crowding and best rank across points. Within each eligible Pareto set, we keep distances within the threshold of its nearest member, then reconsider deferred members. Flat objective spans and zero distance ranges remain finite. This implements r-dominance, distinct from Deb’s reference-point niching.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/rnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_rnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_rnsga2.py) · [Catalogue](index.md)
