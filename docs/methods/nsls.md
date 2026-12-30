# NSLS

**Search in opposite coordinate directions and keep distant trade-offs.** Each coordinate search evaluates the positive and negative of a scaled population difference. `mu` and `delta` are its Gaussian mean and standard deviation. One generation evaluates 2 × N × D designs.

## Example

Run `python examples/algorithms/exam_nsls.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import NSLS, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Two directions for each of two coordinates cost four trials per design per epoch.
    solver = NSLS(epoch=5, pop_size=12, seed=42, mu=0.5, delta=0.1)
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

[B. Chen, W. Zeng, Y. Lin, and D. Zhang, A new local search-based multiobjective optimization algorithm, IEEE Transactions on Evolutionary Computation, 2015, 19(1): 50-73](https://doi.org/10.1109/TEVC.2014.2301794).

The population is updated sequentially during the sweep. As in the supplied farthest-candidate method, the original parents return for nondominated sorting and objective extrema seed the last front. Python includes feasibility in pairwise comparisons and samples two distinct difference donors.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsls.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsls.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsls.py) · [Catalogue](index.md)
