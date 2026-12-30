# PC-SAEA

**Pairwise comparison surrogates for expensive optimization.** A probabilistic radial basis classifier compares trial decisions against elite references in both orders. Shifted distances and cosine density label the training extremes. Holdout accuracy determines whether to follow, reverse or ignore the comparisons.

## Example

Run `python examples/algorithms/exam_pcsaea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import PCSAEA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Set delta to the required holdout agreement. An uncertain model falls back to a random trial.
    solver = PCSAEA(epoch=4, pop_size=16, seed=42, delta=0.8, inner=5)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[Y. Tian, J. Hu, C. He, H. Ma, L. Zhang, and X. Zhang, A pairwise comparison based surrogate-assisted evolutionary algorithm for expensive multi-objective optimization, Swarm and Evolutionary Computation, 2023](https://doi.org/10.1016/j.swevo.2023.101323).

The supplied classifier constructs a quadratic matrix of concatenated ordered decisions. Factoring its Gaussian kernel gives the same two-sided vote without storing those vectors. We use box scaling, treat tied pairs as neutral, maximize agreement when validation is reliable and reverse only on systematic disagreement. The supplied error variables mix accuracy and error. Each epoch selects one real trial.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pcsaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pcsaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pcsaea.py) · [Catalogue](index.md)
