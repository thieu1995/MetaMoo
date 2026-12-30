# AGE-MOEA

**Estimate the front exponent from the point nearest the diagonal.** AGE-MOEA protects axis extremes and ranks other first-front solutions by their two nearest Lp distances to previously selected points divided by their radius. Subsequent fronts use inverse radius. The separate `AGEMOEA2` solver changes both the exponent estimator and distance.

## Example

```python
from metamoo import AGEMOEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = AGEMOEA(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[A. Panichella, An adaptive evolutionary algorithm based on non-euclidean geometry for many-objective optimization, Proceedings of the Genetic and Evolutionary Computation Conference, 2019, 595-603](https://doi.org/10.1145/3321707.3321839).

The paper and MATLAB both use the diagonal projection of a central point. MATLAB divides lower fronts by intercepts before subtracting an unscaled ideal. We translate first and apply the same scale to every front. The shared geometry helper uses distinct axis extremes, full precision, a linear fallback and an exponent cap of 20 for numerical stability.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/agemoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_agemoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_agemoea.py) · [Catalogue](index.md)
