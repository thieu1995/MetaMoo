# SIBEA

**Iteratively remove the least valuable indicator contributor at the worst dominance rank.** Mating is random. The default indicator is unweighted hypervolume with a reference margin of 0.1. A callable `indicator(front)` may return any larger-is-better set score. Above three objectives the default estimates exclusive contributions with `samples` common random sites. One generation evaluates N offspring.

## Example

Run `python examples/algorithms/exam_sibea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SIBEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x holds the retained detail levels of four image layers, from 0 to 1.
    # The two normalized costs approximate file size and visible distortion.
    size = np.array([0.4, 0.3, 0.2, 0.1])
    salience = np.array([0.55, 0.25, 0.15, 0.05])

    def objectives(x):
        return size @ x, salience @ (1 - x) ** 2

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="detail"), objectives=objectives)

    # Add a margin of 0.1 to form the reference point for volume loss.
    model = SIBEA(epoch=5, pop_size=24, seed=42, margin=0.1)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select the closest available design to a desired size and distortion.
    target = np.array([0.4, 0.2])
    plan = min(front, key=lambda a: np.linalg.norm(a.objectives - target))
    print("Detail per layer", plan.solution.round(2))
    print("Size and distortion", plan.objectives)
```

## Reference and implementation review

[E. Zitzler, D. Brockhoff, and L. Thiele, The hypervolume indicator revisited: On the design of Pareto-compliant indicators via weighted integration, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2007, 862-876](https://eckartzitzler.ch/img/publications/zbt2007a.pdf).

Section 4 of the paper ranks by the number of dominators and recomputes loss after every deletion. The supplied code uses nondomination levels and sorts losses just once. We follow the repeated deletion and random tie rule. Because removing a maximum-rank point cannot remove a dominator of a surviving point, complete lower ranks can be retained directly.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sibea.py) · [Catalogue](index.md)
