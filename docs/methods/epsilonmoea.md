# e-MOEA

**Evolve a steady-state population alongside an epsilon-box archive.** `epsilon` sets a positive box width per objective or one width for all. The population supplies a Pareto tournament winner and the archive supplies a random parent. Each epoch performs `pop_size` immediate updates. `best_front` can grow beyond the population budget.

## Example

```python
from metamoo import EpsilonMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = EpsilonMOEA(epoch=5, pop_size=24, seed=42, epsilon=[0.04, 0.06])
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[K. Deb, M. Mohan, and S. Mishra, Towards a quick computation of well-spread Pareto-optimal solutions, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2003, 222-236](https://doi.org/10.1007/3-540-36970-8_16).

The publication uses epsilon dominance to maintain spread. In the MATLAB update a weakly dominating box blocks entry into the same-box branch, while a child dominated by a different box can still be appended. We separate strict box dominance, equality and incomparability. The grid origin is fixed at the initial ideal, and the nearer solution to each box’s lower corner wins. Constraint violation takes priority.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/epsilonmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_epsilonmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_epsilonmoea.py) · [Catalogue](index.md)
