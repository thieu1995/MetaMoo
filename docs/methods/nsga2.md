# NSGA-II

**Elitist selection with constraint dominance and front-local crowding.** Give `Problem` a scalar or vector callback `constraints(x)`, or a batch callback returning one row per solution. A residual at or below zero satisfies the constraint. Encode an equality as `abs(h(x)) - tolerance`. Scale residuals to comparable units before summing. `Agent.violations` holds signed residuals and `Agent.cv` sums their positive parts. Feasible solutions outrank infeasible ones. If none are feasible the first front minimizes total violation. Inspect `agent.feasible` before accepting a design. Each generation adds `pop_size` evaluations.

## Example

```python
from metamoo import NSGA2, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0], [1, 1]), directions=("min","max"),
        objectives=lambda x: (x.sum(), x.prod()),
        constraints=lambda x: [x.sum() - 1.2, 0.2 - x[0]],
    )
    return problem, NSGA2(epoch=12, pop_size=31, seed=42)


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    print([a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan, A fast and elitist multiobjective genetic algorithm: NSGA-II, IEEE Transactions on Evolutionary Computation, 2002, 6(2): 182-197](https://doi.org/10.1109/4235.996017).

Deb et al., Sections III and V, use a rank-first crowded tournament and feasibility-first dominance. The MATLAB implementation follows this ordering by replacing infeasible objectives for sorting, then computes distances in original objectives. We group equal violations directly, avoiding rounding in the replacement. Both implementations carry crowding from the combined splitting front into mating. Constant objectives contribute zero here because dividing by a zero range would produce undefined distances. Unlike the paired MATLAB operator, MetaMoo produces exactly the requested number of children even for odd populations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga2.py) · [Catalogue](index.md)
