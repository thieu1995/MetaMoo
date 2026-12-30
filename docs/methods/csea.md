# CSEA

**Classification-assisted selection with radar-grid references.** A neural classifier learns whether a design escapes strict domination by every reference. Validation errors determine whether to seek high scores, low scores or a random trial. Each epoch evaluates one new design.

## Example

Run `python examples/algorithms/exam_csea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CSEA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Choose fewer references than training points. The four inner rounds use only classifier scores.
    solver = CSEA(epoch=4, pop_size=16, seed=42, references=4, inner=4)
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

[L. Pan, C. He, Y. Tian, H. Wang, X. Zhang, and Y. Jin, A classification based surrogate-assisted evolutionary algorithm for expensive many-objective optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(1): 74-88](https://doi.org/10.1109/TEVC.2018.2802784).

The supplied code uses strict improvement in every coordinate for negative labels. We retain ties as positives and use a standardized ReLU network with Adam and sigmoid output. Validation is stratified and single-class data trigger exploration. The implementation limits infill to one point instead of evaluating a variable number above a threshold.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/csea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_csea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_csea.py) · [Catalogue](index.md)
