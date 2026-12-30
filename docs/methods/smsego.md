# SMS-EGO

**Use optimistic Kriging predictions to maximize S-metric improvement.** Initialization uses 11D−1 Latin hypercube points by default. One trial is evaluated per epoch. `alpha` multiplies predictive standard deviation and `inner` controls the genetic maximization of the acquisition. The acquisition penalizes dominated and epsilon-dominated predictions. Up to three objectives use exact box volumes. Higher dimensions use common seeded samples.

## Example

```python
from metamoo import SMSEGO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SMSEGO(epoch=3, pop_size=12, seed=42, initial=15, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[W. Ponweiser, T. Wagner, D. Biermann, and M. Vincze, Multiobjective optimization on a limited budget of evaluations using model-assisted S-metric selection, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2008, 784-794](https://doi.org/10.1007/978-3-540-87700-4_78).

The paper motivates the model-assisted S-metric and lower confidence bounds. We retain the snapshot’s epsilon schedule and use a configurable confidence multiplier (default 1.96). Its special two-dimensional endpoint formula can include area already covered. We subtract the exact overlap, treat weakly dominated points consistently, and add a positive margin to the reference point even when all costs are negative.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smsego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smsego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smsego.py) · [Catalogue](index.md)
