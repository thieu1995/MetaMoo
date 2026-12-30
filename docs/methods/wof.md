# WOF

**Optimize shared weights for groups of decision variables.** WOF alternates ordinary search and reduced searches during the first `fraction` of epochs. Every `interval` epochs, `anchors` designs each seed a `weight_size` population for `inner` generations. Selected weights are transferred to all initial designs of the block. `base` accepts `nsga2`, `nsga3`, `moead`, `smpso` or `random`.

## Example

Run `python examples/algorithms/exam_wof.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import WOF
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use four groups for 30 variables. Each of the two anchor designs gets a separate search over
    # four weights, then shares the best directions.
    model = WOF(
        epoch=4, pop_size=12, seed=42, groups=4, interval=2, inner=2, anchors=2, weight_size=8, base="nsga2"
    )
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

[H. Zille, H. Ishibuchi, S. Mostaghim, and Y. Nojima, A framework for large-scale multiobjective optimization based on problem transformation, IEEE Transactions on Evolutionary Computation, 2018, 22(2): 260-275](https://doi.org/10.1109/TEVC.2017.2704782).

The framework optimizes grouped weights and transfers them to other designs. This independent version implements multiplicative, additive and bounded piecewise transformations. Groups can be ordered by value, consecutive, random or based on sensitivity to the first objective. The supplied variant uses evaluation thresholds and reevaluates the final transformed anchors. Here block lengths are generations, actual observations are reused, and ordinary search restarts from the merged population. The default random choice uses a seeded stream. Use continuous bounds.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/wof.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_wof.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_wof.py) · [Catalogue](index.md)
