# SPEA2

**Strength fitness and lexicographic archive truncation.** The mating archive is `model.pop`. The first front is `model.best_front`. Set `archive_size` to at least two to choose its capacity independently of `pop_size`. The default uses equal sizes. A larger archive fills over successive iterations. Initialization and each update evaluate `pop_size` solutions. Selection operates on objective values and assumes a box-constrained problem.

## Example

Run `python examples/algorithms/exam_spea2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SPEA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use a mating archive of 16 solutions. Its size can differ from the initial population.
    model = SPEA2(epoch=5, pop_size=24, seed=42, archive_size=16)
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

[E. Zitzler, M. Laumanns, and L. Thiele, SPEA2: Improving the strength Pareto evolutionary algorithm, Proceedings of the Conference on Evolutionary Methods for Design, Optimization and Control with Applications to Industrial Problems, 2001, 95-100](https://doi.org/10.3929/ethz-a-004284029).

The original Algorithm 1 separates offspring and archive sizes. The MATLAB code specializes them to equal sizes. Its sum of dominator strengths, inverse density from the floor of the square root of the pool size, and lexicographic removal all match the report. MetaMoo supports the separate capacities and samples tournament participants with replacement. The distance diagonal is infinite, so a point never counts itself among its neighbors.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/spea2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_spea2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_spea2.py) · [Catalogue](index.md)
