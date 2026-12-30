# DWU

**Spread solutions in decision space using dominance weights.** The distance between two designs is divided by one plus the gap between their dominance weights. Choose comparable units for decision variables because the Euclidean distances use the encoded scale.

## Example

Run `python examples/algorithms/exam_dwu.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DWU
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Inspect agent.solution for each design. Two distinct designs may have very similar objective
    # values.
    model = DWU(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[G. Moreira and L. Paquete, Guiding under uniformity measure in the decision space, Proceedings of the IEEE Latin American Conference on Computational Intelligence, 2019](https://doi.org/10.1109/LACCI47412.2019.9037034).

The proceedings citation identifies the decision-space uniformity method. The exact weighting and initial pair here follow the supplied routine. Its nearest-neighbour search includes unfilled zero rows in the selected matrix. We restrict distances to actual survivors and mask the diagonal when choosing the first pair.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dwu.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dwu.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dwu.py) · [Catalogue](index.md)
