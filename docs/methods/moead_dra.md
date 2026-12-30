# MOEA-D-DRA

**Dynamic resource allocation by relative scalar improvement.** Every epoch contains five subgenerations. Each visits the directions nearest the coordinate axes plus ten-way utility tournament winners, for max(floor(N/5), number of distinct axis representatives) evaluations per subgeneration. Set `utility_period` in subgenerations (default 50). Inspect `utility` and `visits` after solving.

## Example

Run `python examples/algorithms/exam_moead_dra.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDRA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Utility tournaments direct extra evaluations toward subproblems that are still improving.
    model = MOEADDRA(epoch=12, pop_size=30, seed=42)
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

[Q. Zhang, W. Liu, and H. Li, The performance of a new version of MOEA/D on CEC09 unconstrained MOP test instances, Proceedings of the IEEE Congress on Evolutionary Computation, 2009, 203-208](https://doi.org/10.1109/CEC.2009.4982949).

The CEC 2009 procedure reserves extreme directions and redistributes effort according to recent improvement. MATLAB groups five batches and triggers updates from a rounded evaluation count. Here an explicit subgeneration clock avoids skipped or repeated refreshes for small N. The update protects zero baselines and bounds utility below by zero. Sampling for a batch excludes already selected indices. The differential variation follows [MOEA/D-DE](moead_de.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dra.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dra.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dra.py) · [Catalogue](index.md)
