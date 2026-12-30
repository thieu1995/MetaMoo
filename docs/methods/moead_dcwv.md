# MOEA-D-DCWV

**Control the weight distribution with an intermediate objective value.** Set `p` between zero and one for static control. Use `p=None` or `p=-1` for the dynamic landmark rule. For M objectives, `p=1/M` preserves the simplex. Inspect `intermediate` for the last value and `weights` for the transformed vectors.

## Example

Run `python examples/algorithms/exam_moead_dcwv.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDCWV
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # With p=None the intermediate value adapts. Set p to a number for static control.
    model = MOEADDCWV(epoch=5, pop_size=24, seed=42, p=None, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, A distribution control of weight vector set for multi-objective evolutionary algorithms, Proceedings of the Bio-inspired Information and Communication Technologies, Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering, 2019, 70-80](https://doi.org/10.1007/978-3-030-24202-2_6).

Equations 3–7 support both the MATLAB piecewise map and projection of the nearest point on the central ray. The snapshot computes neighbors only once. We rebuild them after each transformation and always transform the original design. Projection via the row mean and guarded inverse weights avoid undefined cosine values at the origin and zero denominators at the endpoints.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dcwv.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dcwv.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dcwv.py) · [Catalogue](index.md)
