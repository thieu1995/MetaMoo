# CNSDE-DVC

**Classify variables by perturbation sensitivity and alternate two differential searches.** `anchors`, `probes` and `repeats` control the up-front tests per variable. `theta` thresholds the variance of changes. `eta` tolerates a small drift between nominal and local mean costs. `radius` is relative to the variable range. Expect ten high-sensitivity and two low-sensitivity rounds per epoch when both groups are nonempty.

## Example

Run `python examples/algorithms/exam_cnsdedvc.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CNSDEDVC
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use small probe counts for a quick demonstration. Classification alone costs 30 × 2 × 3 × 2
    # evaluations on this problem.
    model = CNSDEDVC(epoch=1, pop_size=10, seed=42, anchors=2, probes=3, repeats=2, radius=0.03)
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

[W. Du, W. Zhong, Y. Tang, W. Du and Y. Jin. High-dimensional robust multi-objective optimization for order scheduling. A decision variable classification approach. IEEE Transactions on Industrial Informatics, 2019, 15(1), 293–304](https://doi.org/10.1109/TII.2018.2836189).

The variance test and the 10 to 2 subgeneration schedule come from the supplied implementation. This continuous adaptation uses uniform perturbations clipped to problem bounds in place of the scheduling problem's disturbance model. Every probe is counted. The robustness residual augments any user constraints. Reported costs are nominal.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cnsdedvc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cnsdedvc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cnsdedvc.py) · [Catalogue](index.md)
