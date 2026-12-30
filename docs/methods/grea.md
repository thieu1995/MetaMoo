# GrEA

**Use grid dominance, neighborhood crowding and cell position for selection.** `divisions` specifies the number of intervals per objective. The default follows the dimension-dependent grid in the source. Tournaments check Pareto and grid dominance, then neighborhood crowding. In the splitting front each choice increases nearby ranks to discourage repeated selection.

## Example

```python
from metamoo import GrEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = GrEA(epoch=5, pop_size=24, seed=42, divisions=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[S. Yang, M. Li, X. Liu, and J. Zheng, A grid-based evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2013, 17(5): 721-736](https://doi.org/10.1109/TEVC.2012.2227145).

The paper’s three-level ordering and penalties M+2 for the same cell, M for grid dominance and up to M−1 for neighbors agree with the MATLAB routines. We propagate the largest neighbor penalty to grid-dominated points and give constant objective columns zero cell offset. The original population order is independent of tournament outcome categories.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/grea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_grea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_grea.py) · [Catalogue](index.md)
