# PM-MOEA

**Mine upper and lower activity patterns to guide sparse offspring.** The inner binary search trades pattern support against specificity. `patterns` caps each pattern population, `mining_steps` sets its generations. Pattern scoring never calls the objective. Inspect `lower`, `upper` and `mask` after solving.

## Example

Run `python examples/algorithms/exam_pmmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import PMMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use eight patterns and two mining steps for a short run. Increase both when the first front
    # includes many different sparse supports.
    model = PMMOEA(epoch=5, pop_size=24, seed=42, patterns=8, mining_steps=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[Y. Tian, C. Lu, X. Zhang, F. Cheng, and Y. Jin, A pattern mining based evolutionary algorithm for large-scale sparse multi-objective optimization problems, IEEE Transactions on Cybernetics, 2022, 52(7): 6784-6797](https://doi.org/10.1109/TCYB.2020.3041325).

Both containment objectives and balanced bit exchanges follow the supplied implementation. Its independent draws from filtered upper and lower pools can form an incompatible pair. This port samples a compatible pair jointly, defines empty-set similarity and guards pure bit strings. It suppresses duplicate trials, so an epoch may evaluate fewer than half the population. For very wide supports it samples single-coordinate seeds to limit memory.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pmmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pmmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pmmoea.py) · [Catalogue](index.md)
