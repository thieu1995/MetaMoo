# Izui

**Infer scalarization weights by linear programming and take bounded gradient steps.** `move` limits the change in each variable as a fraction of its range. Use smooth real-valued costs. Each candidate solves its own nonnegative weight problem against the current population.

## Example

Run `python examples/algorithms/exam_izui.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Izui, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Limit each coordinate update to 5% of its range. Smaller values refine local steps.
    solver = Izui(epoch=5, pop_size=12, seed=42, move=0.05)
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

[K. Izui, T. Yamada, S. Nishiwaki, and K. Tanaka, Multiobjective optimization using an aggregative gradient-based method, Structural and Multidisciplinary Optimization, 2015, 51: 173-182](https://doi.org/10.1007/s00158-014-1125-8).

The paper describes adaptive weighting by linear programming. The supplied second LP uses multiples of absolute bounds, which can move directly to a box corner or invert a negative interval. This continuous implementation solves the linearized box subproblem analytically around the incumbent. Nonpositive cost columns are shifted for feasibility. A rejected step leaves the design unchanged.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/izui.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_izui.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_izui.py) · [Catalogue](index.md)
