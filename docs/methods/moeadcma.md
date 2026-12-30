# MOEA-D-CMA

**Use covariance adaptation for selected decomposition subproblems.** Group reciprocal weight vectors into `groups` clusters. Within each cluster a representative uses a full Gaussian sampling batch. Other subproblems use differential evolution. Increasing the number of groups raises the evaluation count.

## Example

Run `python examples/algorithms/exam_moeadcma.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADCMA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Two clustered representatives each sample a Gaussian batch. The other subproblems use DE.
    solver = MOEADCMA(epoch=6, pop_size=18, seed=42, groups=2)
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

[H. Li, Q. Zhang, and J. Deng, Biased multiobjective optimization and decomposition algorithm, IEEE Transactions on Cybernetics, 2017, 47(1): 52-66](https://doi.org/10.1109/TCYB.2015.2507366).

Li et al. bias part of a decomposition search using local CMA strategies. The source ranks sampled solutions together with the incumbent and reassigns stalled representatives. We apply the standard rank-one and rank-mu update with a generation counter per strategy, guard inverse weights on simplex boundaries and defer reassignment to the next sweep.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeadcma.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeadcma.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeadcma.py) · [Catalogue](index.md)
