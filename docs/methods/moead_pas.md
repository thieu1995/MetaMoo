# MOEA-D-PaS

**Choose an Lp scalarization separately for each direction.** The exponent starts at one. At the end of each sweep, the probability of reconsidering it decreases linearly towards zero. The candidate exponents in `powers` may include infinity for the Chebyshev limit. `model.p` stores the current choice for each direction.

## Example

Run `python examples/algorithms/exam_moead_pas.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADPaS
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Choose a separate exponent for each weight. Infinity includes the Chebyshev option.
    model = MOEADPaS(epoch=5, pop_size=24, seed=42, powers=(1, 2, 4, 8, float("inf")))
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

[R. Wang, Q. Zhang, and T. Zhang, Decomposition-based algorithms using Pareto adaptive scalarizing methods, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 821-837](https://doi.org/10.1109/TEVC.2016.2521175).

The authors’ abstract confirms adaptation across the Lp family. Exponent trials, perpendicular-distance selection and the decreasing schedule are based on the MATLAB source. That loop holds the ideal fixed over an entire sweep, so better children can give negative bases and invalid odd roots. We update the ideal before comparison, use scaled absolute norms and give flat objectives a unit denominator.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_pas.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_pas.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_pas.py) · [Catalogue](index.md)
