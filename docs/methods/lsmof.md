# LSMOF

**Optimize distances along paired decision rays using set hypervolume.** For the first `fraction` of epochs, an inner differential evolution search assigns one distance to each ray. Each trial evaluates two designs per anchor. The remaining epochs use NSGA-II survival with `variation` set to `ga` or `de`. The exact hypervolume calculation is best suited to a few objectives.

## Example

Run `python examples/algorithms/exam_lsmof.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import LSMOF, FloatVar, Problem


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

    # Three anchors give six rays. Each reduced epoch costs 6 × 8 × (1 + 2) real evaluations,
    # including the starting weights.
    model = LSMOF(epoch=5, pop_size=24, seed=42, anchors=3, weight_size=8, inner=2, fraction=0.6)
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

[C. He, L. Li, Y. Tian, X. Zhang, R. Cheng, Y. Jin, and X. Yao, Accelerating large-scale multi-objective optimization via problem reformulation, IEEE Transactions on Evolutionary Computation, 2019, 23(6): 949-961](https://doi.org/10.1109/TEVC.2019.2896002).

The supplied search reformulates decision vectors as lengths from opposite bounds and maximizes hypervolume against the population's worst costs. Python uses explicit counts of reduced generations, handles anchor points on the bounds and excludes infeasible designs from the volume. The final search uses constrained Pareto ranks and crowding. All decoded designs count toward the budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/lsmof.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_lsmof.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_lsmof.py) · [Catalogue](index.md)
