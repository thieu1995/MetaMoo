# MOCell

**Mate inside toroidal neighborhoods and feed archive solutions back to cells.** This is synchronous MOCell. All children see the same parent grid. `feedback` sets the maximum number of cells replaced by archive members per generation. Square populations of at least nine give the usual nine-cell neighborhoods. Other sizes use the closest rectangular factorization, with a ring for primes.

## Example

Run `python examples/algorithms/exam_mocell.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOCell
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Arrange the 25 cells on a 5 by 5 grid. Feed back at most four archive members per update.
    model = MOCell(epoch=5, pop_size=25, seed=42, feedback=4)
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

[A. J. Nebro, J. J. Durillo, F. Luna, B. Dorronsoro, and E. Alba, MOCell: A cellular genetic algorithm for multiobjective optimization, International Journal of Intelligent Systems, 2009, 24(7): 726-746](https://doi.org/10.1002/int.20358).

The cellular method uses neighborhood competition and archive feedback. MATLAB silently rounds the population down to a square and accepts any child with an improvement in one objective when violations tie. Here we preserve the requested size and use local crowding to resolve incomparable parent and child pairs. The archive also includes initial nondominated solutions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mocell.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mocell.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mocell.py) · [Catalogue](index.md)
