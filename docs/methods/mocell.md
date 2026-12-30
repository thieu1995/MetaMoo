# MOCell

**Mate inside toroidal neighborhoods and feed archive solutions back to cells.** This is synchronous MOCell. All children see the same parent grid. `feedback` sets the maximum number of cells replaced by archive members per generation. Square populations of at least nine give the usual nine-cell neighborhoods. Other sizes use the closest rectangular factorization, with a ring for primes.

## Example

```python
from metamoo import MOCell
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOCell(epoch=5, pop_size=25, seed=42, feedback=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[A. J. Nebro, J. J. Durillo, F. Luna, B. Dorronsoro, and E. Alba, MOCell: A cellular genetic algorithm for multiobjective optimization, International Journal of Intelligent Systems, 2009, 24(7): 726-746](https://doi.org/10.1002/int.20358).

The cellular method uses neighborhood competition and archive feedback. MATLAB silently rounds the population down to a square and accepts any child with an improvement in one objective when violations tie. Here we preserve the requested size and use local crowding to resolve incomparable parent and child pairs. The archive also includes initial nondominated solutions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mocell.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mocell.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mocell.py) · [Catalogue](index.md)
