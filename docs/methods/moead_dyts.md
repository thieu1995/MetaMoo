# MOEA-D-DYTS

**Choose reproduction operators with dynamic Thompson sampling.** Four DE formulas and one uniform perturbation compete for each evaluation. `cap` bounds the sum of the two Beta parameters per operator, discounting old evidence. Inspect `posterior` and `uses` after solving. Population and neighborhood sizes must be at least six.

## Example

Run `python examples/algorithms/exam_moead_dyts.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDYTS
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # A cap of 12 limits how long older operator successes affect Thompson sampling.
    model = MOEADDYTS(epoch=5, pop_size=30, seed=42, cap=12)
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

[L. Sun and K. Li, Adaptive operator selection based on dynamic Thompson sampling for MOEA/D, Proceedings of the International Conference on Parallel Problem Solving from Nature, 2020, 271-284](https://arxiv.org/abs/2004.10874).

Section 3.3 confirms the one-sided uniform move. The MATLAB reward counts every replacement, including ties. Equation 10 in section 3.4 requires strictly positive fitness improvement. The Python policy checks this before capped replacements, uses the same ideal for both scores and updates only the sampled operator.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dyts.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dyts.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dyts.py) · [Catalogue](index.md)
