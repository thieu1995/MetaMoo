# FLEA

**Sample large decision spaces along reference directions.** The search selects about the square root of the population as references. Gaussian steps gradually shift from differences between references to local directions obtained from neighbours in decision and objective space.

## Example

Run `python examples/algorithms/exam_flea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FLEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # This small ZDT1 example shows the sampling rule. Use your own vectorized Problem for larger
    # decision spaces.
    model = FLEA(epoch=5, pop_size=24, seed=42)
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

[L. Li, C. He, R. Cheng, H. Li, L. Pan, and Y. Jin, A fast sampling based evolutionary algorithm for million-dimensional multiobjective optimization, Swarm and Evolutionary Computation, 2022, 75: 101181](https://doi.org/10.1016/j.swevo.2022.101181).

The MATLAB routine has both neighbourhoods and the angle-penalized reference selection of Li et al. Rounding both local quotas upward can give a negative number of global trials. We cap their combined quota and sample exactly `pop_size` trials. The example exercises the method on a small problem and makes no million-dimensional performance claim.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/flea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_flea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_flea.py) · [Catalogue](index.md)
