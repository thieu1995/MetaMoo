# CoMMEA

**Search for global and local Pareto sets with two cooperating populations.** `global_pop` emphasizes global progress. `pop` retains local trade-offs. `epsilon` bounds the final multiplicative relaxation in the local search. Use problems with nonnegative minimization costs. Inspect the entire final population to include locally optimal points.

## Example

Run `python examples/algorithms/exam_commea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CoMMEA, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # epsilon sets the final relative allowance for local alternatives.
    model = CoMMEA(epoch=5, pop_size=24, seed=42, epsilon=0.2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both sides in decision space. An objective-space plot can hide one of them.
    front = solver.pop.agents
    left = sum(a.solution[0] < 0 for a in front)
    print("Placements left and right", left, len(front) - left)
    print("One position and its costs", front[0].solution, front[0].objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[W. Li, X. Yao, K. Li, R. Wang, T. Zhang, and  L. Wang, Coevolutionary framework for generalized multimodal multi-objective optimization, IEEE/CAA Journal of Automatica Sinica, 2023, 10(7): 1544-1556](https://doi.org/10.1109/JAS.2023.123609).

Local strength uses decision neighborhoods and the global front gates candidates for the local search. The supplied implementation only assigns its neighbor count on one selection branch. Here every branch returns valid mating scores, even on a collapsed population. The quarter-sized global batch rounds to the nearest positive integer and the diversity batch uses N evaluations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/commea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_commea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_commea.py) · [Catalogue](index.md)
