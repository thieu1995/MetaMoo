# REMO

**Expensive optimization by relation learning and prediction.** An adaptive penalty boundary intersection split defines two quality classes. A three-output network learns the better, equivalent and worse relations on ordered pairs. Both orders contribute evidence when screening each trial against both classes.

## Example

Run `python examples/algorithms/exam_remo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import REMO, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Each batch evaluates two points. references sets the number of boundary points used to label training designs.
    solver = REMO(epoch=4, pop_size=16, seed=42, references=4, batch=2, training=30, inner=3)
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

[H. Hao, A. Zhou, H. Qian, and H. Zhang, Expensive multiobjective optimization by relation learning and prediction, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3152582).

The supplied method balances within-class pairs against opposing classes. We retain this sampling and use the shared radar-grid selector. The network uses softmax cross-entropy and Adam. We cap each infill batch, fall back to a stable split on degenerate fronts and use translated objectives for angular association.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/remo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_remo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_remo.py) · [Catalogue](index.md)
