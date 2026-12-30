# KTA2

**Kriging-assisted two-archive search.** Global predictions route each objective to a lower- or upper-tail Kriging model trained on fraction `tau`. Virtual convergence and diversity archives compete for the next batch via a paired test, diversity comparison and variance tournaments.

## Example

Run `python examples/algorithms/exam_kta2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import KTA2, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Tune tau to control overlap between the local models. Each inner round uses surrogate evaluations.
    solver = KTA2(epoch=4, pop_size=16, seed=42, tau=0.75, batch=3, inner=3)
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

[Z. Song, H. Wang, C. He and Y. Jin, A Kriging-assisted two-archive evolutionary algorithm for expensive many-objective optimization, IEEE Transactions on Evolutionary Computation, 2021, 25(6): 1013-1027](https://doi.org/10.1109/TEVC.2021.3073648).

The supplied tail slices have different lengths and the convergence calculation subtracts the ideal twice. We use symmetric subsets, joint range normalization and a paired Wilcoxon test on sorted distances. Fractional-distance spanning tree length approximates the supplied pure-diversity routine. Previously sampled designs are filtered before evaluation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/kta2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_kta2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_kta2.py) · [Catalogue](index.md)
