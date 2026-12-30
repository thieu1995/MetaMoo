# MOEA-DD

**Balance dominance ranks with decomposition and isolated regions.** A steady-state iteration inserts one solution per direction and immediately deletes one. `delta` controls local mating and `theta` scales the perpendicular PBI penalty. A lone member of a region can survive despite a poor rank. For constrained problems the algorithm first removes high-violation individuals in shared regions.

## Example

```python
from metamoo import MOEADD, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, MOEADD(epoch=4, pop_size=20, seed=42, n_neighbors=5, delta=0.9)


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[K. Li, K. Deb, Q. Zhang, and S. Kwong, An evolutionary many-objective optimization algorithm based on dominance and decomposition, IEEE Transactions Evolutionary Computation, 2015, 19(5): 694-716](https://doi.org/10.1109/TEVC.2014.2373386).

We checked the two-stage deletion rule against Algorithms 4–5 and the angular association in equation 6. The supplied incremental routine treats equal vectors as dominating each other and its deletion step can refer to a removed row. Python recomputes exact Pareto levels for the enlarged pool, trading speed for correctness. An exact-size simplex design replaces the paper’s two-layer construction. Supply `ref_dirs` for an explicit design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeadd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeadd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeadd.py) · [Catalogue](index.md)
