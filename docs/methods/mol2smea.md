# MO-L2SMEA

**Linear subspace surrogate search with evolving Gaussian directions.** Each objective sector samples pairs of points and fits scalar Gaussian processes along their connecting lines. An internal NSGA-III search chooses coordinates. One trial per sector is evaluated on the original problem.

## Example

Run `python examples/algorithms/exam_mol2smea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOL2SMEA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Set lines to the number of one-dimensional models per sector. sectors bounds the real evaluation cost.
    solver = MOL2SMEA(epoch=4, pop_size=16, seed=42, lines=3, sectors=2, inner=2)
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

[S. Si, X. Zhang, Y. Tian, S. Yang, L. Zhang, and Y. Jin, Linear Subspace Surrogate Modeling for Large-Scale Expensive Single/Multiobjective Optimization, IEEE Transactions on Evolutionary Computation, 2025](https://doi.org/10.1109/TEVC.2023.3319640).

The supplied candidate selector slices an empty objective block after appending uncertainty. We keep predictions and uncertainty separate, intersect lines with the box analytically and select a novel lower-confidence trial per sector. MetaMoo's Gaussian strategy updates from scalarized local rankings. Initial size is configurable, including the paper-style twice-dimension design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mol2smea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mol2smea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mol2smea.py) · [Catalogue](index.md)
