# MOEA-D-DCWV

**Control the weight distribution with an intermediate objective value.** Set `p` between zero and one for static control. Use `p=None` or `p=-1` for the dynamic landmark rule. For M objectives, `p=1/M` preserves the simplex. Inspect `intermediate` for the last value and `weights` for the transformed vectors.

## Example

```python
from metamoo import MOEADDCWV
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADDCWV(epoch=5, pop_size=24, seed=42, p=None, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, A distribution control of weight vector set for multi-objective evolutionary algorithms, Proceedings of the Bio-inspired Information and Communication Technologies, Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering, 2019, 70-80](https://doi.org/10.1007/978-3-030-24202-2_6).

Equations 3–7 support both the MATLAB piecewise map and projection of the nearest point on the central ray. The snapshot computes neighbors only once. We rebuild them after each transformation and always transform the original design. Projection via the row mean and guarded inverse weights avoid undefined cosine values at the origin and zero denominators at the endpoints.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dcwv.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dcwv.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dcwv.py) · [Catalogue](index.md)
