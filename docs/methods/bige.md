# BiGE

**Balance proximity and crowding with a second two-goal Pareto sort.** Mating compares normalized proximity and sharing penalties. Survival first accepts complete Pareto fronts in the original objectives and re-ranks the splitting front in the two goals. Neighborhood radius is N raised to −1/M. A seed controls both tournament ties and symmetric sharing ties.

## Example

```python
from metamoo import BiGE
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = BiGE(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Li, S. Yang, and X. Liu, Bi-goal evolution for many-objective optimization problems, Artificial Intelligence, 2015, 228: 45-65](https://doi.org/10.1016/j.artint.2015.06.007).

The sharing-function discussion immediately following the paper’s worked example assigns complementary multipliers of 0.5 and 1.5 at equal proximity. MATLAB gives both members 0.5 in that case. We draw one winner per tied pair as specified by the authors. Range normalization treats constant columns as zero.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bige.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bige.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bige.py) · [Catalogue](index.md)
