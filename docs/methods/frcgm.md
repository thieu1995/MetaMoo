# FRCG-M

**Run Fletcher–Reeves conjugate gradients on parallel weighted sums.** Each individual has a fixed simplex weight and a separate direction history. `beta` reduces the trial step and `sigma` sets the required decrease. Use smooth continuous problems. Each numerical Jacobian costs one extra evaluation per free variable.

## Example

Run `python examples/algorithms/exam_frcgm.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FRCGM, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Reduce the step by 40% after a failed decrease check. Finite differences count as evaluations.
    solver = FRCGM(epoch=5, pop_size=12, seed=42, beta=0.6, sigma=0.4)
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

[R. Fletcher and C. M. Reeves, Function minimization by conjugate gradients, The Computer Journal, 1964, 7(2): 149-154](https://doi.org/10.1093/comjnl/7.2.149).

Fletcher and Reeves introduced a scalar optimizer. Multiple simplex weights and geometric backtracking are the supplied multiobjective extension. Python uses only violated residuals for infeasible descent, tests decrease on the projected step and retains the incumbent if every trial fails. Fixed variables have zero derivative and do not trigger evaluations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/frcgm.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_frcgm.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_frcgm.py) · [Catalogue](index.md)
