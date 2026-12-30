# NSGA-II+ARSBX

**Adapt the share of simulated binary crossovers performed in principal coordinates.** Pairs cross in the decision axes or the covariance eigenbasis. `probability` tracks the current share assigned to the original axes. Successful operator labels survive with their carriers. Use real-valued variables.

## Example

```python
from metamoo import NSGA2ARSBX
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = NSGA2ARSBX(epoch=5, pop_size=25, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[L. Pan, W. Xu, L. Li, C. He, and R. Cheng, Adaptive simulated binary crossover for rotated multi-objective optimization, Swarm and Evolutionary Computation, 2021, 60: 100759](https://doi.org/10.1016/j.swevo.2020.100759).

The article motivates adaptive recombination for rotated problems. We follow the snapshot’s logistic adaptation, covariance basis, SBX distribution index 2 and polynomial mutation. Rounding two independent pair counts can give more or fewer than N children. We allocate pairs once and trim one final child when N is odd. Inverse projection precedes bounded mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga2arsbx.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga2arsbx.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga2arsbx.py) · [Catalogue](index.md)
