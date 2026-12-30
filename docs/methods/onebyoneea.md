# one-by-one EA

**Select one point at a time and defer neighbors and dominated points.** The first pass favors points near coordinate axes and then the ideal. Remaining passes reconsider deferred neighbors and dominated points in that order. `zeta` is the initial cosine-distance threshold. First-pass occupancy controls the next threshold. Mating compares selection rank and local isolation.

## Example

```python
from metamoo import OneByOneEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = OneByOneEA(epoch=5, pop_size=24, seed=42, zeta=1.0)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Liu, D. Gong, J. Sun, and Y. Jin, A many-objective evolutionary algorithm using a one-by-one selection strategy, IEEE Transactions on Cybernetics, 2017, 47(9): 2689-2702](https://yiping0liu.github.io/pdf/1by1EA.pdf).

The authors describe de-emphasizing angular neighbors after each selection. We use the MATLAB cosine-distance convention (one minus similarity), order of deferrals and exponential adjustment. Zero vectors have finite distances. For small populations we use at least one neighbor in mating, where the snapshot can sum an empty slice.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/onebyoneea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_onebyoneea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_onebyoneea.py) · [Catalogue](index.md)
