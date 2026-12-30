# SIBEA

**Iteratively remove the least valuable indicator contributor at the worst dominance rank.** Mating is random. The default indicator is unweighted hypervolume with a reference margin of 0.1. A callable `indicator(front)` may return any larger-is-better set score. Above three objectives the default estimates exclusive contributions with `samples` common random sites. One generation evaluates N offspring.

## Example

Run `python examples/algorithms/exam_sibea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Add a margin of 0.1 to form the reference point for volume loss.
    model = SIBEA(epoch=5, pop_size=24, seed=42, margin=0.1)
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

[E. Zitzler, D. Brockhoff, and L. Thiele, The hypervolume indicator revisited: On the design of Pareto-compliant indicators via weighted integration, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2007, 862-876](https://eckartzitzler.ch/img/publications/zbt2007a.pdf).

Section 4 of the paper ranks by the number of dominators and recomputes loss after every deletion. The supplied code uses nondomination levels and sorts losses just once. We follow the repeated deletion and random tie rule. Because removing a maximum-rank point cannot remove a dominator of a surviving point, complete lower ranks can be retained directly.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sibea.py) · [Catalogue](index.md)
