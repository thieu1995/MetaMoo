# r-NSGA-II

**Refine Pareto ties by weighted distance to aspiration points.** `points` contains one or more target objective vectors in user units. Positive-sum `weights` may be shared or supplied per target. `delta` is the final indifference threshold. Each candidate keeps its best rank across targets.

## Example

Run `python examples/algorithms/exam_rnsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import RNSGA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Give two aspiration points. Delta controls how close two distances can be before they tie.
    model = RNSGA2(epoch=5, pop_size=24, seed=42, points=[[0.2, 0.8], [0.8, 0.2]], delta=0.15)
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

[L. B. Said, S. Bechikh, and K. Ghedira, The r-dominance: A new dominance relation for interactive evolutionary multicriteria decision making, IEEE Transactions on Evolutionary Computation, 2010, 14(5): 801-818](https://doi.org/10.1109/TEVC.2010.2041060).

The paper orders Pareto-incomparable candidates by relative closeness. We reproduce the snapshot’s linear reduction of the threshold, front-local crowding and best rank across points. Within each eligible Pareto set, we keep distances within the threshold of its nearest member, then reconsider deferred members. Flat objective spans and zero distance ranges remain finite. This implements r-dominance, distinct from Deb’s reference-point niching.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rnsga2.py) · [Catalogue](index.md)
