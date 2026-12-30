# RVEAa

**Regenerate empty reference directions to explore irregular fronts.** The first N vectors follow RVEA’s scale adaptation. A second set of N unit vectors explores the front and changes after each generation. The working population can exceed N. Angular truncation limits final output to N, with N evaluations per epoch.

## Example

```python
from metamoo import RVEAa
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = RVEAa(epoch=8, pop_size=24, seed=42, fr=0.2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[R. Cheng, Y. Jin, M. Olhofer, and B. Sendhoff, A reference vector guided evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 773-791](https://doi.org/10.1109/TEVC.2016.2519378).

Section VI and Algorithm 4 describe preserving occupied exploratory vectors and regenerating empty ones in the translated objective range. We retain MATLAB’s angular truncation and filter by constrained dominance to avoid losing feasible points to infeasible dominators. We normalize regenerated vectors and use positive fallback spans when objectives collapse.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rveaa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rveaa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rveaa.py) · [Catalogue](index.md)
