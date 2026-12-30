# EIM-EGO

**Evaluate the expected improvement matrix against every current Pareto point.** Set `criterion` to `euclidean`, `max` or `hypervolume`. The acquisition score is the smallest aggregated improvement over all incumbent Pareto points. `initial` defaults to 11D − 1. Each epoch adds one real observation. `pop_size` and `inner` control the acquisition search.

## Example

```python
from metamoo import EIMEGO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = EIMEGO(epoch=3, pop_size=24, seed=42, criterion="hypervolume", initial=20, inner=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[D. Zhan, Y. Cheng, and J. Liu, Expected improvement matrix-based infill criteria for expensive multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(6): 956-975](https://doi.org/10.1109/TEVC.2017.2697503).

The publication proposes matrix-based infill. The three reductions in the MATLAB code operate across objectives before taking the minimum over incumbent points. We reproduce those reductions, including the normalized 1.1 hypervolume reference. Zero predictive variance uses the deterministic improvement limit. The inner search uses MetaMoo’s GA and Gaussian Kriging without the fixed 100 by 100 budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/eimego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_eimego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_eimego.py) · [Catalogue](index.md)
