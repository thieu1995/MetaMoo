# BCE-MOEA-D

**Adaptive exploration of sparse Pareto niches alongside decomposition.** The non-Pareto population uses inverse Tchebycheff scalarization or `aggregation="pbi"`. Its local mating probability is `delta=0.9`, with a default neighborhood of 10% (at least two members). The ordinary replacement cap defaults to 1% rounded up. Each extra Pareto child competes globally for one slot. Each epoch costs N to 2N evaluations. Read the maintained Pareto set from `best_front`.

## Example

```python
from metamoo import BCEMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = BCEMOEAD(epoch=5, pop_size=24, seed=42, aggregation="inverse", delta=0.9)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://bura.brunel.ac.uk/bitstream/2438/12127/1/Fulltext.pdf).

The paper's MOEA/D experiments divide by the weights in TCH and also evaluate PBI. The MATLAB version implements the inverse TCH case with one global replacement for a Pareto child. We preserve its two-way exchange and expose both scalarizations. The neighborhood floor avoids invalid two-parent draws for small N. The [BCE-IBEA](bce_ibea.md) niche safeguards apply here too.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bce_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bce_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bce_moead.py) · [Catalogue](index.md)
