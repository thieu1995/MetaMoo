# I-SIBEA

**Steer hypervolume selection with accepted and rejected trade-offs.** Supply `choose(front)` returning an index into the raw objective matrix at each interaction. The default chooses the smallest weighted maximum shortfall from the current ideal, using `point` as positive scales. `interactions` controls the update frequency. The example runs without a human in the loop.

## Example

Run `python examples/algorithms/exam_isibea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ISIBEA, FloatVar, Problem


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

    # Use different objective scales to simulate preference. Supply choose for a human decision.
    model = ISIBEA(epoch=5, pop_size=14, seed=42, point=[0.6, 0.3], interactions=2)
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

[T. Chugh, K. Sindhya, J. Hakanen, and K. Miettinen, An interactive simple indicator-based evolutionary algorithm (I-SIBEA) for multiobjective optimization problems, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2015, 277-291](https://doi.org/10.1007/978-3-319-15934-8_19).

The paper elicits preferred and nonpreferred solutions. We use one preferred point per interaction, matching the snapshot’s simulated decision maker. Its MATLAB volume routine indexes weights by sorted slice number, losing the association with objective regions. Here exclusive volume excludes boxes worse than rejected points and receives extra weight inside the preferred box. We use exact integration through three objectives and seeded sampling above three. With no rejected point the weighting stays neutral.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/isibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_isibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_isibea.py) · [Catalogue](index.md)
