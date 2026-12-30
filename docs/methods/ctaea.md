# C-TAEA

**Coordinate convergence and diversity archives for constrained search.** The convergence archive `pop` favors feasible points. If still under capacity it ranks infeasible solutions by violation and scalarized objective. The diversity archive `diversity` fills subregions that are poorly represented in `pop`. Each generation shares N children and evaluates each once. Use `ref_dirs` to supply N reference directions.

## Example

```python
from metamoo import CTAEA, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, CTAEA(epoch=5, pop_size=24, seed=42)


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[K. Li, R. Chen, G. Fu and X. Yao, Two-Archive Evolutionary Algorithm for Constrained Multiobjective Optimization, IEEE Transactions on Evolutionary Computation 23(2), 2019, 303–315](https://arxiv.org/abs/1711.07907).

Algorithms 1–5 specify angular association, inverse Chebyshev scoring and restricted mating. MATLAB computes the second parent’s probability within CA alone, and an infeasible pair can return a third individual. We use the CA share of the combined population that is nondominated, and break tournament ties within the drawn pair. Only the diagonal is masked when measuring neighbor distance, so equal points can be pruned.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ctaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ctaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ctaea.py) · [Catalogue](index.md)
