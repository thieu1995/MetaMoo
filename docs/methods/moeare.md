# MOEA-RE

**Reevaluate perturbed decisions and select robust archive representatives.** `radius` controls independent uniform disturbances as a fraction of each coordinate range. `alpha` filters old records relative to the current sample. `interest` bounds new records per epoch. The final agents carry nominal objectives and `records` stores the noisy observations used for selection.

## Example

Run `python examples/algorithms/exam_moeare.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEARE, FloatVar, Problem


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

    # Use radius=0.02 for disturbances of up to 2% of each variable's range. The evaluation count
    # includes repeated archive probes.
    model = MOEARE(epoch=5, pop_size=24, seed=42, radius=0.02, interest=8)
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

[Z. He, G. G. Yen, and J. Lv, Evolutionary multiobjective optimization with robustness enhancement, IEEE Transactions on Evolutionary Computation, 2020, 24(3): 494-507](https://doi.org/10.1109/TEVC.2019.2933444).

The original approach relies on a problem-specific perturbation operator. Here the default is a clipped uniform perturbation on real variables. Override `perturb` for another model. Disturbed scores drive tournaments and survival. Repeated selections of the same archive entry are suppressed in final modal assignment. The final population can have fewer than N distinct representatives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moeare.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moeare.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moeare.py) · [Catalogue](index.md)
