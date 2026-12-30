# PM-MOEA

**Mine upper and lower activity patterns to guide sparse offspring.** The inner binary search trades pattern support against specificity. `patterns` caps each pattern population, `mining_steps` sets its generations. Pattern scoring never calls the objective. Inspect `lower`, `upper` and `mask` after solving.

## Example

Run `python examples/algorithms/exam_pmmoea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import PMMOEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each coordinate controls a sensor. Zero turns it off, one runs it at full power.
    # Six locations carry most of the signal. Weak sensors can be left inactive.
    signal = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5] + [0.02] * 24)

    def objectives(x):
        power = x.mean()
        loss = signal @ (1 - x) ** 2 / signal.sum()
        return power, loss

    problem = Problem(FloatVar([0.0] * 30, [1.0] * 30, name="power"), objectives=objectives)

    # Use eight patterns and two mining steps for a short run. Increase both when the first front
    # includes many different sparse supports.
    model = PMMOEA(epoch=5, pop_size=24, seed=42, patterns=8, mining_steps=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Both costs are fractions. Minimize the larger one to select a compromise.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Active sensor indices", np.flatnonzero(plan.solution > 0))
    print("Power fraction and signal loss", plan.objectives)
```

## Reference and implementation review

[Y. Tian, C. Lu, X. Zhang, F. Cheng, and Y. Jin, A pattern mining based evolutionary algorithm for large-scale sparse multi-objective optimization problems, IEEE Transactions on Cybernetics, 2022, 52(7): 6784-6797](https://doi.org/10.1109/TCYB.2020.3041325).

Both containment objectives and balanced bit exchanges follow the supplied implementation. Its independent draws from filtered upper and lower pools can form an incompatible pair. This port samples a compatible pair jointly, defines empty-set similarity and guards pure bit strings. It suppresses duplicate trials, so an epoch may evaluate fewer than half the population. For very wide supports it samples single-coordinate seeds to limit memory.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/pmmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_pmmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_pmmoea.py) · [Catalogue](index.md)
