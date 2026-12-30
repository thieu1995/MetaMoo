# K-RVEA

**Use Kriging uncertainty and reference-vector coverage to select expensive evaluations.** For continuous bounds, an initial Latin hypercube uses `11*D-1` evaluations unless `initial` is supplied. Each epoch runs `inner` model generations and evaluates up to `mu` fresh trials. The working archive trains the next model. `evaluated` records all true solutions and `best_front` is a bounded nondominated summary.

## Example

```python
from metamoo import KRVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=3)
    model = KRVEA(epoch=3, pop_size=15, seed=42, initial=18, inner=4, mu=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[T. Chugh, Y. Jin, K. Miettinen, J. Hakanen, and K. Sindhya, A surrogate- assisted reference vector guided evolutionary algorithm for computationally expensive many-objective optimization, IEEE Transactions on Evolutionary Computation, 2018, 22(1): 129-142](https://doi.org/10.1109/TEVC.2016.2622301).

The original selection procedure compares changes in the number of inactive fixed vectors. It uses average predictive standard deviation for exploration, while the supplied code averages variances. We follow the paper and count actual insertions when shrinking the training set. The Gaussian models use a linear trend when identifiable and likelihood selection over isotropic scales instead of DACE’s continuous anisotropic fit. Duplicate training sites are merged.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/krvea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_krvea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_krvea.py) · [Catalogue](index.md)
