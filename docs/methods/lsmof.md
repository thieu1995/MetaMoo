# LSMOF

**Optimize distances along paired decision rays using set hypervolume.** For the first `fraction` of epochs, an inner differential evolution search assigns one distance to each ray. Each trial evaluates two designs per anchor. The remaining epochs use NSGA-II survival with `variation` set to `ga` or `de`. The exact hypervolume calculation is best suited to a few objectives.

## Example

Run `python examples/algorithms/exam_lsmof.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import LSMOF
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Three anchors give six rays. Each reduced epoch costs 6 × 8 × (1 + 2) real evaluations,
    # including the starting weights.
    model = LSMOF(epoch=5, pop_size=24, seed=42, anchors=3, weight_size=8, inner=2, fraction=0.6)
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

[C. He, L. Li, Y. Tian, X. Zhang, R. Cheng, Y. Jin, and X. Yao, Accelerating large-scale multi-objective optimization via problem reformulation, IEEE Transactions on Evolutionary Computation, 2019, 23(6): 949-961](https://doi.org/10.1109/TEVC.2019.2896002).

The supplied search reformulates decision vectors as lengths from opposite bounds and maximizes hypervolume against the population's worst costs. Python uses explicit counts of reduced generations, handles anchor points on the bounds and excludes infeasible designs from the volume. The final search uses constrained Pareto ranks and crowding. All decoded designs count toward the budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lsmof.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lsmof.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lsmof.py) · [Catalogue](index.md)
