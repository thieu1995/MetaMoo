# NMPSO

**Balance convergence and shifted density in a hybrid particle and genetic search.** NMPSO guides the swarm from the top tenth of a fitness-ranked archive. After the swarm update it also recombines each archived solution with a mate from the top half. `nfe_counter` includes both search stages.

## Example

```python
from metamoo import NMPSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = NMPSO(epoch=5, pop_size=16, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Q. Lin, S. Liu, Q. Zhu, C. Tang, R. Song, J. Chen, C. A. Coello Coello, K. Wong, and J. Zhang, Particle swarm optimization with a balanceable fitness estimation for many-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2018, 22(1): 32-46](https://doi.org/10.1109/TEVC.2016.2631279).

The publication identifies balanceable fitness estimation as the ranking mechanism. The eight weighting cases, randomized coefficients and extra guide-minus-memory velocity term were taken from the MATLAB algorithm description and checked structurally. Their numerical values have not been independently verified against the full article. The code avoids undefined scores at the ideal point, on constant objectives and with a singleton archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nmpso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nmpso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nmpso.py) · [Catalogue](index.md)
