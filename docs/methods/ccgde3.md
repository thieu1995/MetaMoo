# CCGDE3

**Cooperate across two randomly partitioned variable groups using GDE3.** Each group contains ceil(0.8 × N) full solutions. Only its own coordinate block evolves directly. The remaining variables come from nondominated partners in the other group. Use at least two real decision variables.

## Example

Run `python examples/algorithms/exam_ccgde3.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CCGDE3
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # With 24 requested survivors each group contains 20 designs. Each epoch evaluates 40 trials.
    # Inspect solver.blocks to see the seeded partition.
    model = CCGDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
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

[L. M. Antonio and C. A. Coello Coello, Use of cooperative coevolution for solving large scale multiobjective optimization problems, Proceedings of the IEEE Congress on Evolutionary Computation, 2013, 2758-2765](https://doi.org/10.1109/CEC.2013.6557903).

The supplied second group reads its updated values from Population1 instead of Population2. Each Python group retains its own survivors, and both draw collaborators from a frozen snapshot before either group changes. GDE3 handles pairwise competition and iterative truncation. NSGA-II crowding selects the combined population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ccgde3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ccgde3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ccgde3.py) · [Catalogue](index.md)
