# BCE-IBEA

**Pareto niche exploration coupled to epsilon-IBEA.** The Pareto population (`model.archive`) keeps up to N non-dominated points. The indicator population (`model.pop`) uses `kappa` from IBEA. At most one nearby indicator member triggers an exploratory child. The indicator population selects again before its regular N offspring. An update therefore costs between N and 2N evaluations. Use `best_front` to read the Pareto population.

## Example

```python
from metamoo import BCEIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = BCEIBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://scispace.com/pdf/pareto-or-non-pareto-bi-criterion-evolution-in-5c150g1fb0.pdf).

The MATLAB code implements the variable-radius exploration of Algorithm 2 and product-based removal from dense niches. We retain the pre-truncation non-dominated count in the radius multiplier. For fewer than four members its index can select the infinite self-distance. We use the furthest available neighbor when there are fewer than three and zero radius for a singleton. The non-Pareto component uses the [corrected IBEA scale](ibea.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bce_ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bce_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bce_ibea.py) · [Catalogue](index.md)
