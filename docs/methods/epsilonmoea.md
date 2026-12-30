# e-MOEA

**Evolve a steady-state population alongside an epsilon-box archive.** `epsilon` sets a positive box width per objective or one width for all. The population supplies a Pareto tournament winner and the archive supplies a random parent. Each epoch performs `pop_size` immediate updates. `best_front` can grow beyond the population budget.

## Example

Run `python examples/algorithms/exam_epsilonmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import EpsilonMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # The two box widths apply to f1 and f2 separately. They control archive resolution.
    model = EpsilonMOEA(epoch=5, pop_size=24, seed=42, epsilon=[0.04, 0.06])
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

[K. Deb, M. Mohan, and S. Mishra, Towards a quick computation of well-spread Pareto-optimal solutions, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2003, 222-236](https://doi.org/10.1007/3-540-36970-8_16).

The publication uses epsilon dominance to maintain spread. In the MATLAB update a weakly dominating box blocks entry into the same-box branch, while a child dominated by a different box can still be appended. We separate strict box dominance, equality and incomparability. The grid origin is fixed at the initial ideal, and the nearer solution to each box’s lower corner wins. Constraint violation takes priority.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/epsilonmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_epsilonmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_epsilonmoea.py) · [Catalogue](index.md)
