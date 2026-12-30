# MOEA-D-FRRMAB

**Select four differential operators by recent fitness-rate rank.** `window` stores operator choices and summed fractional improvements. `decay` reduces credit by rank and `exploration` scales the upper confidence bound. Use at least six individuals and six neighbors. With the default resource allocation, an epoch consists of five subgenerations.

## Example

Run `python examples/algorithms/exam_moead_frrmab.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADFRRMAB
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Rank operators by the last 16 rewards. Decay discounts operators with lower ranks.
    model = MOEADFRRMAB(epoch=5, pop_size=30, seed=42, window=16, decay=0.9)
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

[K. Li, A. Fialho, S. Kwong, and Q. Zhang, Adaptive operator selection with bandits for a multiobjective evolutionary algorithm based on decomposition, IEEE Transactions on Evolutionary Computation, 2014, 18(1): 114-130](https://colalab.ai/publications/LiFKZ14.pdf).

The four formulas, including the sign of the target term, follow section IV of the paper. MATLAB can include the target among the five donors. Here all donor indices differ from the target and the first two operators always cross at least one coordinate. An untried operator gets priority. A zero reward window uses zero credits and finite exploration scores, avoiding 0/0.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_frrmab.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_frrmab.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_frrmab.py) · [Catalogue](index.md)
