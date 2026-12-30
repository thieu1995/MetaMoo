# MOEA-D-PFE

**Estimate radial front shape and filter directions by an alpha shape.** Every `frequency` fraction of the run, fit the normalized front’s L1 radius as a function of direction. In two objectives `alpha` limits gaps between samples. In three and four objectives it bounds simplex circumradii. Larger problems and `alpha=float('inf')` skip support filtering. `rays` sets the number of candidate directions.

## Example

```python
from metamoo import MOEADPFE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADPFE(epoch=8, pop_size=24, seed=42, frequency=0.25, rays=256, alpha=0.35)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, A multi-objective evolutionary algorithm using weight vector arrangement based on Pareto front estimation, Transaction of the Japanese Society for Evolutionary Computation (Japanese), 2021, 12(2): 45-60](https://doi.org/10.11394/tjpnsec.12.45).

The [authors’ abstract](https://cir.nii.ac.jp/crid/1390009294937756800) describes response-surface estimation and alpha-shape support. MATLAB branches on installed toolboxes for RBF or kriging. Python consistently fits a regularized Gaussian RBF, using local fits beyond 256 unique samples. As in our VOV implementation the design uses a simplex grid or seeded sample. Candidate dominance filtering is blocked to bound memory. Degenerate triangulations fall back to the available rays.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_pfe.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_pfe.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_pfe.py) · [Catalogue](index.md)
