# MOEA-D-DCWV

**Control the weight distribution with an intermediate objective value.** Set `p` between zero and one for static control. Use `p=None` or `p=-1` for the dynamic landmark rule. For M objectives, `p=1/M` preserves the simplex. Inspect `intermediate` for the last value and `weights` for the transformed vectors.

## Example

Run `python examples/algorithms/exam_moead_dcwv.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDCWV, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # With p=None the intermediate value adapts. Set p to a number for static control.
    model = MOEADDCWV(epoch=5, pop_size=24, seed=42, p=None, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, A distribution control of weight vector set for multi-objective evolutionary algorithms, Proceedings of the Bio-inspired Information and Communication Technologies, Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering, 2019, 70-80](https://doi.org/10.1007/978-3-030-24202-2_6).

Equations 3–7 support both the MATLAB piecewise map and projection of the nearest point on the central ray. The snapshot computes neighbors only once. We rebuild them after each transformation and always transform the original design. Projection via the row mean and guarded inverse weights avoid undefined cosine values at the origin and zero denominators at the endpoints.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_dcwv.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_dcwv.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_dcwv.py) · [Catalogue](index.md)
