# BCE-MOEA-D

**Adaptive exploration of sparse Pareto niches alongside decomposition.** The non-Pareto population uses inverse Tchebycheff scalarization or `aggregation="pbi"`. Its local mating probability is `delta=0.9`, with a default neighborhood of 10% (at least two members). The ordinary replacement cap defaults to 1% rounded up. Each extra Pareto child competes globally for one slot. Each epoch costs N to 2N evaluations. Read the maintained Pareto set from `best_front`.

## Example

Run `python examples/algorithms/exam_bce_moead.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import BCEMOEAD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Use inverse scalarization and choose neighbors for mating with probability 0.9.
    model = BCEMOEAD(epoch=5, pop_size=24, seed=42, aggregation="inverse", delta=0.9)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://bura.brunel.ac.uk/bitstream/2438/12127/1/Fulltext.pdf).

The paper's MOEA/D experiments divide by the weights in TCH and also evaluate PBI. The MATLAB version implements the inverse TCH case with one global replacement for a Pareto child. We preserve its two-way exchange and expose both scalarizations. The neighborhood floor avoids invalid two-parent draws for small N. The [BCE-IBEA](bce_ibea.md) niche safeguards apply here too.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/bce_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_bce_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_bce_moead.py) · [Catalogue](index.md)
