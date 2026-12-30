# GDE3

**Pairwise weak dominance with iterative crowding truncation.** Use at least four candidates, `scale` in (0, 2] and `cr` in [0, 1]. Each update evaluates one DE/rand/1/bin trial per target. Feasibility takes priority. Two infeasible candidates compete on their vectors of positive residuals. An infeasible trial has to weakly dominate its parent to replace it. A feasible incomparable pair can temporarily enlarge the population.

## Example

```python
from metamoo import GDE3
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[S. Kukkonen and J. Lampinen, GDE3: The third evolution step of generalized differential evolution, Proceedings of the IEEE Congress on Evolutionary Computation, 2005, 443-450](https://www.egr.msu.edu/~kdeb/papers/k2005013.pdf).

The trial comparison in Section 3 gives priority to the trial on objective equality. The MATLAB code follows this rule and recomputes crowding after each deletion. Its shared variation operator instead uses the target as base with replacement and an extra polynomial mutation. We retain the paper's three distinct donors and forced crossover coordinate, and ignore negative slack when ranking violations. This corrects the 0.2.0 treatment of equal trials and one-shot truncation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gde3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gde3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gde3.py) · [Catalogue](index.md)
