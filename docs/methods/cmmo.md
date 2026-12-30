# CMMO

**Share offspring between joint-space and decision-space populations.** The main group combines strength and density in both spaces. The second group maintains alternate decisions using relaxed dominance. The relaxation is initially zero and cycles during the middle of a run. Inspect `helper` for alternative placements.

## Example

Run `python examples/algorithms/exam_cmmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMMO, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # Both groups contain 24 designs and share the same set of new trials.
    model = CMMO(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both sides in decision space. An objective-space plot can hide one of them.
    front = solver.best_front
    left = sum(a.solution[0] < 0 for a in front)
    print("Placements left and right", left, len(front) - left)
    print("One position and its costs", front[0].solution, front[0].objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[F. Ming, W. Gong, L. Wang, and L. Gao, Balancing convergence and diversity in objective and decision spaces for multimodal multi-objective optimization, IEEE Transactions on Emerging Topics in Computational Intelligence, 2023, 7(2): 474-486](https://doi.org/10.1109/TETCI.2022.3221940).

The supplied helper compares both directions to positive epsilon, so swapping two rows may reverse the outcome. Here dominance requires a margin in the improving direction, symmetrically. Decision density leads both mating tournaments and crowding is evaluated in the two relevant spaces. Integer batch sizes preserve the total offspring budget for odd N.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmmo.py) · [Catalogue](index.md)
