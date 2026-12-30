# WOF

**Optimize shared weights for groups of decision variables.** WOF alternates ordinary search and reduced searches during the first `fraction` of epochs. Every `interval` epochs, `anchors` designs each seed a `weight_size` population for `inner` generations. Selected weights are transferred to all initial designs of the block. `base` accepts `nsga2`, `nsga3`, `moead`, `smpso` or `random`.

## Example

Run `python examples/algorithms/exam_wof.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import WOF, FloatVar, Problem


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

    # Use four groups for 30 variables. Each of the two anchor designs gets a separate search over
    # four weights, then shares the best directions.
    model = WOF(
        epoch=4, pop_size=12, seed=42, groups=4, interval=2, inner=2, anchors=2, weight_size=8, base="nsga2"
    )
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
```

## Reference and implementation review

[H. Zille, H. Ishibuchi, S. Mostaghim, and Y. Nojima, A framework for large-scale multiobjective optimization based on problem transformation, IEEE Transactions on Evolutionary Computation, 2018, 22(2): 260-275](https://doi.org/10.1109/TEVC.2017.2704782).

The framework optimizes grouped weights and transfers them to other designs. This independent version implements multiplicative, additive and bounded piecewise transformations. Groups can be ordered by value, consecutive, random or based on sensitivity to the first objective. The supplied variant uses evaluation thresholds and reevaluates the final transformed anchors. Here block lengths are generations, actual observations are reused, and ordinary search restarts from the merged population. The default random choice uses a seeded stream. Use continuous bounds.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/wof.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_wof.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_wof.py) · [Catalogue](index.md)
