# MOEA-D-VOV

**Estimate front coverage with projected virtual objective vectors.** Every `period` epochs for at most `updates` rounds, project nearby normalized archive points onto `rays` directions. `threshold` controls projection acceptance. Greedy farthest-point sampling with p = 0.5 retains representative directions. Virtual points guide weights only and never count as objective evaluations.

## Example

Run `python examples/algorithms/exam_moead_vov.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADVOV
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Try two coverage updates, two epochs apart, using 256 virtual directions.
    model = MOEADVOV(epoch=5, pop_size=24, seed=42, period=2, updates=2, rays=256)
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

[T. Takagi, K. Takadama, and H. Sato, Weight vector arrangement using virtual objective vectors in decomposition-based MOEA, Proceedings of the IEEE Congress on Evolutionary Computation, 2021, 1462-1469](https://doi.org/10.1109/CEC45853.2021.9504954).

The [CEC 2021 abstract, contribution 326](https://cec2021.mini.pw.edu.pl/upload/CEC-2021/_IEEE-CEC-2021-paper-abstracts.pdf#page=58) supports supplementing front estimates with virtual points. Projection, the half-norm and the 5000-point history follow the supplied code. We use a simplex lattice or a seeded simplex sample for large pools in place of ILD. The implementation processes projections in blocks and updates nearest distances incrementally. If too few distinct points exist, previous directions complete the design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_vov.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_vov.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_vov.py) · [Catalogue](index.md)
