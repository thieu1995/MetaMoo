# I-DBEA

**Replace one direction at a time using intercepts and adaptive feasibility tolerance.** Each offspring competes against incumbents in random order. Within the violation tolerance, perpendicular distance takes priority, with axial distance resolving ties. A candidate can replace at most one incumbent. Pass `ref_dirs` to fix the directions.

## Example

```python
from metamoo import IDBEA, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    model = IDBEA(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Asafuddoula, T. Ray, and R. Sarker, A decomposition-based evolutionary algorithm for many objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(3): 445-460](https://doi.org/10.1109/TEVC.2014.2339823).

The paper describes systematic reference sampling and adaptive epsilon control. The reviewed MATLAB variant prioritizes perpendicular distance strictly. We implement that variant with MetaMoo’s simplex design and use mean violation times feasible fraction as its adaptive tolerance. A candidate below tolerance also displaces an incumbent outside tolerance, a case missed by the MATLAB Boolean expression. The intercept fit uses shifted coordinates and falls back to ranges for singular systems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/idbea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_idbea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_idbea.py) · [Catalogue](index.md)
