# MOEA-D

**Neighborhood replacement with five scalarization choices.** The default `aggregation="tchebycheff"` and up to ten neighbors retain the previous MetaMoo settings. Choose `"pbi"` and `theta=5` for the MATLAB default. Other options are `"weighted_sum"`, `"normalized"` and `"inverse"`. To supply weights set `ref_dirs` to one nonnegative direction per population member. Each update evaluates N children sequentially and updates affected neighbors immediately. `best_front` reads the bounded external archive.

## Example

```python
from metamoo import MOEAD
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = MOEAD(epoch=5, pop_size=24, seed=42, aggregation="pbi", theta=5, n_neighbors=6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Q. Zhang and H. Li, MOEA/D: A multiobjective evolutionary algorithm based on decomposition, IEEE Transactions on Evolutionary Computation, 2007, 11(6): 712-731](https://doi.org/10.1109/TEVC.2007.892759).

Section II of Zhang and Li describes weighted sum, Tchebycheff and boundary intersection. MATLAB offers two extra Tchebycheff variants and defaults to PBI. Its cosine expression can divide by zero at the ideal point. We compute the projection and residual directly. Zero ranges use scale one. We floor Tchebycheff weights at 1e-6. MetaMoo retains N subproblems, using uniform weights in two dimensions and seeded simplex weights with axes otherwise, unless directions are supplied.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead.py) · [Catalogue](index.md)
