# CNSDE-DVC

**Classify variables by perturbation sensitivity and alternate two differential searches.** `anchors`, `probes` and `repeats` control the up-front tests per variable. `theta` thresholds the variance of changes. `eta` tolerates a small drift between nominal and local mean costs. `radius` is relative to the variable range. Expect ten high-sensitivity and two low-sensitivity rounds per epoch when both groups are nonempty.

## Example

Run `python examples/algorithms/exam_cnsdedvc.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import CNSDEDVC, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Set the fraction of server capacity reserved in each of 30 time slots.
    # The profile below is illustrative. Replace it with measured peak fractions.
    demand = np.linspace(0.25, 1.0, 30)

    def objectives(x):
        shortfall = np.maximum(demand - x, 0)
        return x.mean(), np.mean(shortfall**2)

    problem = Problem(
        FloatVar([0.0] * len(demand), [1.0] * len(demand), name="reserved"), objectives=objectives
    )

    # Use small probe counts for a quick demonstration. Classification alone costs 30 × 2 × 3 × 2
    # evaluations on this problem.
    model = CNSDEDVC(epoch=1, pop_size=10, seed=42, anchors=2, probes=3, repeats=2, radius=0.03)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select a plan near 40% average capacity and inspect its remaining shortfall.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.4))
    print("Capacity in the first five slots", plan.solution[:5].round(2))
    print("Mean reservation and mean squared shortfall", plan.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[W. Du, W. Zhong, Y. Tang, W. Du and Y. Jin. High-dimensional robust multi-objective optimization for order scheduling. A decision variable classification approach. IEEE Transactions on Industrial Informatics, 2019, 15(1), 293–304](https://doi.org/10.1109/TII.2018.2836189).

The variance test and the 10 to 2 subgeneration schedule come from the supplied implementation. This continuous adaptation uses uniform perturbations clipped to problem bounds in place of the scheduling problem's disturbance model. Every probe is counted. The robustness residual augments any user constraints. Reported costs are nominal.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/cnsdedvc.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_cnsdedvc.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_cnsdedvc.py) · [Catalogue](index.md)
