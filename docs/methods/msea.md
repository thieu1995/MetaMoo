# MSEA

**Switch steady-state selection between convergence, spacing and joint improvement.** MSEA changes stages within a generation according to Pareto ranks and neighbor spacing. `stage_counts` counts trials launched in each of the three stages. A generation makes N sequential trials.

## Example

Run `python examples/algorithms/exam_msea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MSEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use pop_size >= 3 for two-neighbor spacing. More epochs give the population time to enter the
    # diversity stages.
    model = MSEA(epoch=5, pop_size=24, seed=42)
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

[Y. Tian, C. He, R. Cheng, and X. Zhang, A multi-stage evolutionary algorithm for better diversity preservation in multi-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2021, 51(9): 5880-5894](https://doi.org/10.1109/TSMC.2019.2956288).

The supplied incremental rank routine uses weak comparisons even for duplicates. MetaMoo recomputes constrained fronts after each accepted trial and explicitly skips equal cost and violation pairs. This retains the stage transitions and replacement tests at a higher sorting cost. Normalization stays fixed within the generation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/msea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_msea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_msea.py) · [Catalogue](index.md)
