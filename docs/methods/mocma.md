# MO-CMA

**Adapt one Gaussian mutation distribution per survivor.** Every parent proposes one child and updates its success probability. `sigma` is the initial step size in decision units. `covariance` stores one square matrix per survivor, so this variant is most practical at modest decision dimensions.

## Example

Run `python examples/algorithms/exam_mocma.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOCMA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Set sigma in the same units as the decision variables. Smaller values give shorter initial steps.
    solver = MOCMA(epoch=12, pop_size=16, seed=42, sigma=0.3)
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

[C. Igel, N. Hansen, and S. Roth, Covariance matrix adaptation for multi- objective optimization, Evolutionary computation, 2007, 15(1): 1-28](https://doi.org/10.1162/evco.2007.15.1.1).

Igel, Hansen and Roth describe independent success-based adaptation. We implement the supplied rank-and-crowding variant and retain unrepaired means for the boundary penalty. The covariance path uses the scale that generated the trial. The supplied script divides the step by an already updated scale. Constraint violations take precedence in ranking.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mocma.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mocma.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mocma.py) · [Catalogue](index.md)
