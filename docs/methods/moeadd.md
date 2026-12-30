# MOEA-DD

**Balance dominance ranks with decomposition and isolated regions.** A steady-state iteration inserts one solution per direction and immediately deletes one. `delta` controls local mating and `theta` scales the perpendicular PBI penalty. A lone member of a region can survive despite a poor rank. For constrained problems the algorithm first removes high-violation individuals in shared regions.

## Example

Run `python examples/algorithms/exam_moeadd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADD, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # With probability 0.9, parents come from the five neighboring subproblems.
    model = MOEADD(epoch=4, pop_size=20, seed=42, n_neighbors=5, delta=0.9)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # A constraint is satisfied at or below zero. Never assume a short run found feasibility.
    feasible = [a for a in front if a.cv == 0]
    if feasible:
        choice = min(feasible, key=lambda a: a.objectives[0])
        print("Feasible trade-offs", len(feasible))
        print("Lowest first objective among them", choice.objectives)
        print("Decision vector", choice.solution)
    else:
        print("Smallest total violation", min(a.cv for a in front))
```

## Reference and implementation review

[K. Li, K. Deb, Q. Zhang, and S. Kwong, An evolutionary many-objective optimization algorithm based on dominance and decomposition, IEEE Transactions Evolutionary Computation, 2015, 19(5): 694-716](https://doi.org/10.1109/TEVC.2014.2373386).

We checked the two-stage deletion rule against Algorithms 4–5 and the angular association in equation 6. The supplied incremental routine treats equal vectors as dominating each other and its deletion step can refer to a removed row. Python recomputes exact Pareto levels for the enlarged pool, trading speed for correctness. An exact-size simplex design replaces the paper’s two-layer construction. Supply `ref_dirs` for an explicit design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeadd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeadd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeadd.py) · [Catalogue](index.md)
