# MMEA-WI

**Weight the additive epsilon indicator by decision-space proximity.** The external archive spreads survivors across both spaces. After 40% of the run, the most isolated archive design can generate local offspring. Each epoch evaluates roughly one tenth of N, with a minimum of one trial.

## Example

Run `python examples/algorithms/exam_mmeawi.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MMEAWI, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # Each epoch creates three trials here. kappa scales the epsilon indicator.
    model = MMEAWI(epoch=15, pop_size=30, seed=42, kappa=0.05)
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

[W. Li, T. Zhang, R. Wang, and H. Ishibuchi, Weighted indicator-based evolutionary algorithm for multimodal multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2021, 25(6): 1064-1078](https://doi.org/10.1109/TEVC.2021.3078441).

The source masks the objective matrix twice during archive pruning and keeps deleted decision neighbors. MetaMoo recomputes both sets over the remaining entries. Weighted indicator losses are also updated over surviving candidates, with constant decision ranges and zero indicator columns guarded. Distinct decisions at equal cost remain in the archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mmeawi.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mmeawi.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mmeawi.py) · [Catalogue](index.md)
