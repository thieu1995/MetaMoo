# MTS

**Grade three local searches along competing trajectories.** Each active trajectory tests coordinate, subset and shrinking-grid search `probes` times. The best search runs `steps` more times. Only the top `foreground` trajectories stay active. Grid spacing below `tolerance` stops refinement, so budget for more than one evaluation per trajectory.

## Example

Run `python examples/algorithms/exam_mts.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MTS, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Use short searches here. Increase probes and steps when evaluations are inexpensive.
    solver = MTS(epoch=2, pop_size=5, seed=42, probes=1, steps=1, foreground=2, tolerance=0.08)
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

[L. Y. Tseng and C. Chen, Multiple trajectory search for unconstrained / constrained multi-objective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2009, 1951-1958](https://doi.org/10.1109/CEC.2009.4983179).

The source uses the three-search grading strategy of Tseng and Chen. The third routine tests whether spacing is below the threshold while reducing it further and discards its grade. This version refines only active coordinates above the tolerance, accumulates the grade, uses scalar bounds and applies constraint dominance. The approximation set is thinned by maximin spacing.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mts.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mts.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mts.py) · [Catalogue](index.md)
