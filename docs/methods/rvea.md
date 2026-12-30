# RVEA

**Select one representative per occupied reference vector by angle-penalized distance.** `alpha` shapes the increasing angular penalty. `fr` sets the fraction of epochs between vector rescalings. Supply `ref_dirs` for an explicit design. Survivor counts may vary with direction coverage, while each epoch still evaluates `pop_size` children. Within a region, feasible candidates take precedence.

## Example

```python
from metamoo import RVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = RVEA(epoch=10, pop_size=28, seed=42, alpha=2, fr=0.2)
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

We checked the translated objectives, angular penalty, and periodic range adaptation against the authors’ environmental selection and adaptation procedures. MATLAB may produce zero vectors for constant columns. We preserve the corresponding original scale, clamp angular roundoff and allow a one-member population to regenerate by mutation. MetaMoo uses an exact-size simplex design by default.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rvea.py) · [Catalogue](index.md)
