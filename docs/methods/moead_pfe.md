# MOEA-D-PFE

**Estimate radial front shape and filter directions by an alpha shape.** Every `frequency` fraction of the run, fit the normalized front’s L1 radius as a function of direction. In two objectives `alpha` limits gaps between samples. In three and four objectives it bounds simplex circumradii. Larger problems and `alpha=float('inf')` skip support filtering. `rays` sets the number of candidate directions.

## Example

Run `python examples/algorithms/exam_moead_pfe.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADPFE, FloatVar, Problem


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

    # Probe 256 rays every quarter of the run. Alpha controls the size of accepted gaps.
    model = MOEADPFE(epoch=8, pop_size=24, seed=42, frequency=0.25, rays=256, alpha=0.35)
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

[T. Takagi, K. Takadama, and H. Sato, A multi-objective evolutionary algorithm using weight vector arrangement based on Pareto front estimation, Transaction of the Japanese Society for Evolutionary Computation (Japanese), 2021, 12(2): 45-60](https://doi.org/10.11394/tjpnsec.12.45).

The [authors’ abstract](https://cir.nii.ac.jp/crid/1390009294937756800) describes response-surface estimation and alpha-shape support. MATLAB branches on installed toolboxes for RBF or kriging. Python consistently fits a regularized Gaussian RBF, using local fits beyond 256 unique samples. As in our VOV implementation the design uses a simplex grid or seeded sample. Candidate dominance filtering is blocked to bound memory. Degenerate triangulations fall back to the available rays.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_pfe.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_pfe.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_pfe.py) · [Catalogue](index.md)
