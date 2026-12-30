# GDE3

**Pairwise weak dominance with iterative crowding truncation.** Use at least four candidates, `scale` in (0, 2] and `cr` in [0, 1]. Each update evaluates one DE/rand/1/bin trial per target. Feasibility takes priority. Two infeasible candidates compete on their vectors of positive residuals. An infeasible trial has to weakly dominate its parent to replace it. A feasible incomparable pair can temporarily enlarge the population.

## Example

Run `python examples/algorithms/exam_gde3.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import GDE3
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Scale the donor difference by 0.5 and use a crossover rate of 0.5 for the trial vector.
    model = GDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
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

[S. Kukkonen and J. Lampinen, GDE3: The third evolution step of generalized differential evolution, Proceedings of the IEEE Congress on Evolutionary Computation, 2005, 443-450](https://www.egr.msu.edu/~kdeb/papers/k2005013.pdf).

The trial comparison in Section 3 gives priority to the trial on objective equality. The MATLAB code follows this rule and recomputes crowding after each deletion. Its shared variation operator instead uses the target as base with replacement and an extra polynomial mutation. We retain the paper's three distinct donors and forced crossover coordinate, and ignore negative slack when ranking violations. This corrects the 0.2.0 treatment of equal trials and one-shot truncation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gde3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gde3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gde3.py) · [Catalogue](index.md)
