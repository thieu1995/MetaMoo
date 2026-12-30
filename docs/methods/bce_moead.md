# BCE-MOEA-D

**Adaptive exploration of sparse Pareto niches alongside decomposition.** The non-Pareto population uses inverse Tchebycheff scalarization or `aggregation="pbi"`. Its local mating probability is `delta=0.9`, with a default neighborhood of 10% (at least two members). The ordinary replacement cap defaults to 1% rounded up. Each extra Pareto child competes globally for one slot. Each epoch costs N to 2N evaluations. Read the maintained Pareto set from `best_front`.

## Example

Run `python examples/algorithms/exam_bce_moead.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import BCEMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use inverse scalarization and choose neighbors for mating with probability 0.9.
    model = BCEMOEAD(epoch=5, pop_size=24, seed=42, aggregation="inverse", delta=0.9)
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

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://bura.brunel.ac.uk/bitstream/2438/12127/1/Fulltext.pdf).

The paper's MOEA/D experiments divide by the weights in TCH and also evaluate PBI. The MATLAB version implements the inverse TCH case with one global replacement for a Pareto child. We preserve its two-way exchange and expose both scalarizations. The neighborhood floor avoids invalid two-parent draws for small N. The [BCE-IBEA](bce_ibea.md) niche safeguards apply here too.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bce_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bce_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bce_moead.py) · [Catalogue](index.md)
