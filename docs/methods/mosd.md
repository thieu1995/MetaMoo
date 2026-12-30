# MOSD

**Seek a common descent direction by minimizing the norm of a gradient combination.** Use smooth continuous objectives. `step` sets the maximum move length. Failed moves halve the shared step and restart the trajectory from the archive. Successful steps grow back toward the initial length.

## Example

Run `python examples/algorithms/exam_mosd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOSD, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Start with a move of length 0.1. Each free coordinate needs a finite-difference evaluation.
    solver = MOSD(epoch=5, pop_size=12, seed=42, step=0.1)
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

[X. Liu and A. C. Reynolds, A multiobjective steepest descent method with applications to optimal well control, Computational Geosciences, 2016, 20: 355-374](https://doi.org/10.1007/s10596-016-9562-7).

The MATLAB direction uses only two gradients and can divide by zero at a stationary point. Here the two-gradient minimizer is computed by segment projection, with a simplex-constrained quadratic minimization for larger sets. The adaptive step and archive restart come from the supplied population version. Infeasible designs use the sum of violated gradients.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mosd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mosd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mosd.py) · [Catalogue](index.md)
