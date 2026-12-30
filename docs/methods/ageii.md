# AGE-II

**Minimize the worst additive approximation errors to an epsilon archive.** `epsilon` is the grid width in objective units. Set it to zero for exact archive coordinates. `targets` holds the nondominated grid corners used in reduction. `best_front` contains evaluated solutions from the survivor population. This is Wagner and Neumann’s AGE-II.

## Example

Run `python examples/algorithms/exam_ageii.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import AGEII
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Each archive cell is 0.1 objective units wide. Smaller cells retain finer distinctions.
    model = AGEII(epoch=5, pop_size=24, seed=42, epsilon=0.1)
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

[M. Wagner and F. Neumann, A fast approximation-guided evolutionary multi-objective algorithm, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2013, 687-694](https://cs.adelaide.edu.au/~markus/pub/2013gecco-age2.pdf).

Algorithms 1–3 increment the archive by one grid cell. MATLAB ranks floor-scaled coordinates but then tests the original objectives plus one and keeps multiple representatives per cell. We use one lower corner per cell and shift by epsilon in objective units. Mating retains rank i with probability 1/i, then compares crowding as in section 3.2. The approximation score assumes an unconstrained problem.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ageii.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ageii.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ageii.py) · [Catalogue](index.md)
