# IBEA

**Adaptive additive-epsilon indicator selection.** `kappa` controls exponential selection pressure (default 0.05). Smaller positive values penalize candidates that another member strongly outperforms. Fitness combines directed additive-epsilon comparisons after per-objective range normalization. During environmental selection the worst candidate is repeatedly removed while the scale stays fixed. Exposes the additive-epsilon variant for box constraints. Each generation evaluates N candidates.

## Example

```python
from metamoo import IBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = IBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[E. Zitzler and S. Kunzli, Indicator-based selection in multiobjective search, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2004, 832-842](https://www.sop.tik.ee.ethz.ch/publicationListFiles/zk2004a.pdf).

Zitzler and Künzli define a single maximum absolute indicator for adaptive scaling. The MATLAB routine computes column-specific maxima but uses the removed row's index into that vector to update every column. Those two operations can disagree. We use one scale, exclude self-contributions and aggregate in log space. Constant objectives contribute zero. Binary tournament winners have smaller log loss.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ibea.py) · [Catalogue](index.md)
