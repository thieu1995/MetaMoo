# MP-MMEA

**Evolve sparse masks across subpopulations that split and merge.** Guide vectors track coordinate activation on the first front and in nearby masks. Later groups face an additional overlap objective. `interval` sets the number of generations between checks for shared or missing modes. Use binary or real variables whose bounds contain zero.

## Example

Run `python examples/algorithms/exam_mpmmea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MPMMEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # A short interval demonstrates the checks for merging or splitting groups. Inspect solver.mask
    # and solver.groups after the run.
    model = MPMMEA(epoch=5, pop_size=24, seed=42, interval=2)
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

[Y. Tian, R. Liu, X. Zhang, H. Ma, K. C. Tan, and Y. Jin, A multipopulation evolutionary algorithm for solving large-scale multimodal multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2021, 25(3): 405-418](https://doi.org/10.1109/TEVC.2020.3044711).

The MATLAB version uses floor division to partition candidates, which can discard a remainder. MetaMoo distributes those slots across groups, limits division to groups of at least two and counts fresh evaluations after restructuring. Boolean activation frequencies are converted to real averages before smoothing. The default check interval is 50 generations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mpmmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mpmmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mpmmea.py) · [Catalogue](index.md)
