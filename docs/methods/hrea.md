# HREA

**Preserve separated local Pareto fronts according to a hierarchy of trade-offs.** `epsilon` controls the tolerated relative degradation on nonnegative cost functions. Use `hierarchy` to inspect all retained local and global alternatives. `best_front` reports only the global nondominated layer of the final hierarchy.

## Example

Run `python examples/algorithms/exam_hrea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import HREA, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # Increase epsilon to retain more distant local trade-offs.
    model = HREA(epoch=5, pop_size=24, seed=42, epsilon=0.3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both sides in decision space. An objective-space plot can hide one of them.
    front = solver.hierarchy.agents
    left = sum(a.solution[0] < 0 for a in front)
    print("Placements left and right", left, len(front) - left)
    print("One position and its costs", front[0].solution, front[0].objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[W. Li, X. Yao, T. Zhang, R. Wang, and L. Wang, Hierarchy ranking method for multimodal multi-objective optimization with local Pareto fronts, IEEE Transactions on Evolutionary Computation, 2023, 27(1), 98–110](https://doi.org/10.1109/TEVC.2022.3155757).

The supplied code excludes nearby decisions before testing progressively weaker fronts and promotes underrepresented layers in mating. Python calculates the geometric range in log space, handles single-member archives and uses strict Pareto comparisons for ties. The hierarchy becomes the final population, so a user can inspect each layer via solve().

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/hrea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_hrea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_hrea.py) · [Catalogue](index.md)
