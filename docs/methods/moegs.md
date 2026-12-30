# MO-EGS

**Estimate descent directions from Gaussian probes and adapt the exploration scale.** `samples` probes and one directional trial are evaluated per individual per generation. `step` initializes the standard deviation in decision units. The result archive includes probes as well as accepted trials.

## Example

Run `python examples/algorithms/exam_moegs.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEGS, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Eight probes plus one trial per design keep this example small. Raise samples for smoother estimates.
    solver = MOEGS(epoch=5, pop_size=12, seed=42, samples=8, step=0.1)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[C. K. Goh, Y. S. Ong, K. C. Tan, and E. J. Teoh, An investigation on evolutionary gradient search for multi-objective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2008](https://doi.org/10.1109/CEC.2008.4631304).

The supplied gradient search only defines weights for two and three objectives. Here independent simplex draws generalize the two-objective weighting to any dimension. The estimator uses actual repaired displacements. A flat response gives zero displacement and the step is bounded even after successive failures. Feasibility takes precedence in replacement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moegs.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moegs.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moegs.py) · [Catalogue](index.md)
