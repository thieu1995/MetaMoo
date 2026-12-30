# MOEA-D-PFE

**Estimate radial front shape and filter directions by an alpha shape.** Every `frequency` fraction of the run, fit the normalized front’s L1 radius as a function of direction. In two objectives `alpha` limits gaps between samples. In three and four objectives it bounds simplex circumradii. Larger problems and `alpha=float('inf')` skip support filtering. `rays` sets the number of candidate directions.

## Example

Run `python examples/algorithms/exam_moead_pfe.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADPFE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Probe 256 rays every quarter of the run. Alpha controls the size of accepted gaps.
    model = MOEADPFE(epoch=8, pop_size=24, seed=42, frequency=0.25, rays=256, alpha=0.35)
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

[T. Takagi, K. Takadama, and H. Sato, A multi-objective evolutionary algorithm using weight vector arrangement based on Pareto front estimation, Transaction of the Japanese Society for Evolutionary Computation (Japanese), 2021, 12(2): 45-60](https://doi.org/10.11394/tjpnsec.12.45).

The [authors’ abstract](https://cir.nii.ac.jp/crid/1390009294937756800) describes response-surface estimation and alpha-shape support. MATLAB branches on installed toolboxes for RBF or kriging. Python consistently fits a regularized Gaussian RBF, using local fits beyond 256 unique samples. As in our VOV implementation the design uses a simplex grid or seeded sample. Candidate dominance filtering is blocked to bound memory. Degenerate triangulations fall back to the available rays.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_pfe.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_pfe.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_pfe.py) · [Catalogue](index.md)
