# OSP-NSDE

**Objective-space prediction for nondominated differential evolution.** Aligned fronts form time series. When hypervolume improves sufficiently or the tenth generation is reached, an autoregression predicts targets. A bounded local search follows each target, then a Gaussian mixture fills vacant slots. Count actual calls via `nfe_counter`.

## Example

Run `python examples/algorithms/exam_ospnsde.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import OSPNSDE, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Run through generation ten to trigger prediction. Each local search also consumes real evaluations.
    solver = OSPNSDE(epoch=11, pop_size=12, seed=42, horizon=4, steps=2)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[E. Guerrero-Pena, A. F. R. Araujo, Multi-objective evolutionary algorithm with prediction in the objective space, Information Sciences, 2019, 501: 293-316](https://doi.org/10.1016/j.ins.2019.05.091).

The supplied version calls MATLAB ARX, constrained optimization and a variational mixture. Here diagonal least-squares AR(1), SciPy SLSQP and a regularized mixture fitted to hard clusters perform these roles. The hypervolume reference stays fixed per prediction window, with shared Monte Carlo samples beyond three objectives. We retain MetaMoo NSDE between forecasts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ospnsde.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ospnsde.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ospnsde.py) · [Catalogue](index.md)
