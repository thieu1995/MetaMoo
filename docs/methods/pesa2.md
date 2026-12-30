# PESA-II

**Choose occupied objective cells before choosing parents.** `divisions` sets the number of bins per objective. A tournament between two cells favors the less crowded cell. Each step evaluates `pop_size` children even when the surviving front is smaller.

## Example

Run `python examples/algorithms/exam_pesa2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import PESA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Split each axis into eight bins. Select a cell first, then draw a parent inside it.
    model = PESA2(epoch=5, pop_size=24, seed=42, divisions=8)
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

[D. W. Corne, N. R. Jerram, J. D. Knowles, and M. J. Oates, PESA-II: Region-based selection in evolutionary multiobjective optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2001, 283-290](https://www.researchgate.net/publication/239062948_PESA-II_Region-based_selection_in_evolutionary_multiobjective_optimization).

The paper describes selection on occupied hyperboxes followed by a draw within the chosen box. The MATLAB tournaments and repeated deletion from the fullest boxes implement this idea. We retain its generational update, initial full population and fixed bin count. Flat objectives map to bin zero. MetaMoo also takes constraint violation into account during front extraction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pesa2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pesa2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pesa2.py) · [Catalogue](index.md)
