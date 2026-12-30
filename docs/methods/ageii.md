# AGE-II

**Minimize the worst additive approximation errors to an epsilon archive.** `epsilon` is the grid width in objective units. Set it to zero for exact archive coordinates. `targets` holds the nondominated grid corners used in reduction. `best_front` contains evaluated solutions from the survivor population. This is Wagner and Neumann’s AGE-II.

## Example

```python
from metamoo import AGEII
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = AGEII(epoch=5, pop_size=24, seed=42, epsilon=0.1)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Wagner and F. Neumann, A fast approximation-guided evolutionary multi-objective algorithm, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2013, 687-694](https://cs.adelaide.edu.au/~markus/pub/2013gecco-age2.pdf).

Algorithms 1–3 increment the archive by one grid cell. MATLAB ranks floor-scaled coordinates but then tests the original objectives plus one and keeps multiple representatives per cell. We use one lower corner per cell and shift by epsilon in objective units. Mating retains rank i with probability 1/i, then compares crowding as in section 3.2. The approximation score assumes an unconstrained problem.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ageii.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ageii.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ageii.py) · [Catalogue](index.md)
