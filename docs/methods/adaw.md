# AdaW

**Generate weights from archive points in uncovered niches.** An external archive holds at most twice the population size. Each epoch visits all subproblems. Every five percent of the run, until the last tenth, isolated archive solutions can introduce a new direction. Redundant and then crowded directions are removed to restore the requested size.

## Example

Run `python examples/algorithms/exam_adaw.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import AdaW
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Each direction compares five neighboring weights. New directions target gaps in the archive.
    model = AdaW(epoch=10, pop_size=24, seed=42, n_neighbors=5)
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

[M. Li and X. Yao, What weights work for you? Adapting weights for any Pareto front shape in decomposition-based evolutionary multiobjective optimisation, Evolutionary Computation, 2020, 28(2): 227-253](https://arxiv.org/abs/1709.02679).

Sections 3.2–3.6 agree with the two niche radii in the snapshot. Its admission test accepts any equality and its mode operation checks only one duplicate group. MetaMoo applies the objective-sum tie break in equation 4 and compares the worst weights across all groups tied for maximum multiplicity as specified after equation 7. A singleton archive has no measurable niche radius and skips adaptation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/adaw.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_adaw.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_adaw.py) · [Catalogue](index.md)
