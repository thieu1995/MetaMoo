# NSGA-II-SDR

**Strengthen dominance by comparing convergence within adaptive angular niches.** The nearest angular separations define the niche width. Within a niche lower summed normalized cost wins. Across niches a solution must improve by a factor that grows with angle. The previous best layer sets the upper scale.

## Example

```python
from metamoo import NSGA2SDR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = NSGA2SDR(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Tian, R. Cheng, X. Zhang, Y. Su, and Y. Jin, A strengthened dominance relation considering convergence and diversity for evolutionary many- objective optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(2): 331-345](https://doi.org/10.1109/TEVC.2018.2866854).

The paper introduces adaptive angular niches. We follow the MATLAB sum-distance criterion and conditional range scaling. The angle order statistic is taken over unique nearest angles as in the source, excluding self-pairs. A positive floor handles coincident directions. Rounded duplicates are removed when enough distinct survivors remain, preserving the requested size even on constant objectives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga2sdr.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga2sdr.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga2sdr.py) · [Catalogue](index.md)
