# g-NSGA-II

**Prioritize solutions Pareto-comparable to an aspiration point.** Supply `point` in the same units and direction as the raw objective values. A candidate that meets every aspiration or misses every aspiration enters the preferred group. Pareto rank and crowding order each group. `best_front` reports the ordinary nondominated survivors.

## Example

```python
from metamoo import GNSGA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GNSGA2(epoch=5, pop_size=24, seed=42, point=[0.4, 0.7])
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[J. Molina, L. V. Santana, A .G. Hernandez-Diaz, C. A. Coello Coello, and R. Caballero, g-dominance: Reference point based dominance for multiobjective metaheuristics, European Journal of Operational Research, 2009, 197(2): 685-692](https://doi.org/10.1016/j.ejor.2008.07.015).

The paper defines a preference class from comparison with a reference point. MATLAB adds a fixed 10¹⁰ penalty to the other group. We order the groups directly so preference works at large scales without loss of precision. Feasibility takes precedence. Internal costs and the supplied point both respect maximization flags.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gnsga2.py) · [Catalogue](index.md)
