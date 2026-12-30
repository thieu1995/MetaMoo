# CPS-MOEA

**Preselect differential trials using nearest-neighbour classification.** `candidates` controls how many designs compete per parent. The classifier votes using two training archives. Only one trial per parent reaches the objective function, regardless of the number of candidates.

## Example

Run `python examples/algorithms/exam_cpsmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CPSMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Three trials compete for each evaluation. Increase candidates to spend more effort on
    # prediction at the same evaluation budget.
    model = CPSMOEA(epoch=5, pop_size=24, seed=42, candidates=3)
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

[J. Zhang, A. Zhou, and G. Zhang, A classification and Pareto domination based multiobjective evolutionary algorithm, Proceedings of the IEEE Congress on Evolutionary Computation, 2015, 2883-2890](https://doi.org/10.1109/CEC.2015.7257247).

The two labelled populations, five-neighbour vote and differential preselection agree with the classification and Pareto-dominance scheme. The supplied classifier persists between calls and assumes five training points. Here labels belong to one solver run and the vote is capped for small archives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cpsmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cpsmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cpsmoea.py) · [Catalogue](index.md)
