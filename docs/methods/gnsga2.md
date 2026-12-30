# g-NSGA-II

**Prioritize solutions Pareto-comparable to an aspiration point.** Supply `point` in the same units and direction as the raw objective values. A candidate that meets every aspiration or misses every aspiration enters the preferred group. Pareto rank and crowding order each group. `best_front` reports the ordinary nondominated survivors.

## Example

Run `python examples/algorithms/exam_gnsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import GNSGA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # The two aspiration levels are in objective units. They define the preferred region.
    model = GNSGA2(epoch=5, pop_size=24, seed=42, point=[0.4, 0.7])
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

[J. Molina, L. V. Santana, A .G. Hernandez-Diaz, C. A. Coello Coello, and R. Caballero, g-dominance: Reference point based dominance for multiobjective metaheuristics, European Journal of Operational Research, 2009, 197(2): 685-692](https://doi.org/10.1016/j.ejor.2008.07.015).

The paper defines a preference class from comparison with a reference point. MATLAB adds a fixed 10¹⁰ penalty to the other group. We order the groups directly so preference works at large scales without loss of precision. Feasibility takes precedence. Internal costs and the supplied point both respect maximization flags.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gnsga2.py) · [Catalogue](index.md)
