# DN-NSGA-II

**Compete against nearby decisions and preserve separated designs during survival.** `factor` specifies how many distinct rivals to sample before choosing the nearest in decision space. It defaults to half the population. Objective crowding breaks mating ties and decision crowding breaks environmental ties. This is a multimodal optimizer for a stationary problem.

## Example

Run `python examples/algorithms/exam_dnnsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DNNSGA2, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # factor=6
    model = DNNSGA2(epoch=5, pop_size=24, seed=42)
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

[J. Liang, C. Yue, and B. Qu. Multimodal multi-objective optimization: A preliminary study, Proceedings of the IEEE Congress on Evolutionary Computation, 2016, 2454-2461](https://doi.org/10.1109/CEC.2016.7744093).

The paper samples competitors from the remaining population. The supplied tournament samples with replacement and can compare a parent to itself. Python excludes the incumbent and draws distinct opponents. It uses one full generation of children and carries objective crowding from the combined fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dnnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dnnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dnnsga2.py) · [Catalogue](index.md)
