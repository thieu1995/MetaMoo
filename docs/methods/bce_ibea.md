# BCE-IBEA

**Pareto niche exploration coupled to epsilon-IBEA.** The Pareto population (`model.archive`) keeps up to N non-dominated points. The indicator population (`model.pop`) uses `kappa` from IBEA. At most one nearby indicator member triggers an exploratory child. The indicator population selects again before its regular N offspring. An update therefore costs between N and 2N evaluations. Use `best_front` to read the Pareto population.

## Example

Run `python examples/algorithms/exam_bce_ibea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import BCEIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # The Pareto population explores gaps while kappa scales the indicator-based selection pressure.
    model = BCEIBEA(epoch=5, pop_size=24, seed=42, kappa=0.05)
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

[M. Li, S. Yang, and X. Liu, Pareto or non-Pareto: Bi-criterion evolution in multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 645-665](https://scispace.com/pdf/pareto-or-non-pareto-bi-criterion-evolution-in-5c150g1fb0.pdf).

The MATLAB code implements the variable-radius exploration of Algorithm 2 and product-based removal from dense niches. We retain the pre-truncation non-dominated count in the radius multiplier. For fewer than four members its index can select the infinite self-distance. We use the furthest available neighbor when there are fewer than three and zero radius for a singleton. The non-Pareto component uses the [corrected IBEA scale](ibea.md).

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bce_ibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bce_ibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bce_ibea.py) · [Catalogue](index.md)
