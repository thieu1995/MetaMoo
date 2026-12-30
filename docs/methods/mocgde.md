# MOCGDE

**Combine conjugate gradients on aligned variables with differential trials on conflicting ones.** `search_size` limits the number of descent trajectories and `pop_size` bounds the nondominated archive. Each step evaluates a numerical Jacobian and up to ten trials per trajectory. Use smooth continuous problems.

## Example

Run `python examples/algorithms/exam_mocgde.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOCGDE, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Run six trajectories and keep up to twelve trade-offs in the result archive.
    solver = MOCGDE(epoch=5, pop_size=12, seed=42, search_size=6)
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

[Y. Tian, H. Chen, H. Ma, X. Zhang, K. C. Tan, and Y. Jin, Integrating conjugate gradients into evolutionary algorithms for large-scale continuous multi-objective optimization, IEEE/CAA Journal of Automatica Sinica, 2022, 9(10): 1801-1817](https://doi.org/10.1109/JAS.2022.105875).

The supplied conflict test checks whether a coordinate has both positive and negative objective derivatives. This is retained with a zero-conflict guard. Failed searches restart from the archive, clearing conjugate history. Constraint restoration uses the sum of gradients of violated residuals. All gradient probes and line-search trials are counted.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mocgde.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mocgde.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mocgde.py) · [Catalogue](index.md)
