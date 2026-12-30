# MO_Ring_PSO_SCD

**Maintain personal and ring archives using crowding in two spaces.** Each particle learns from its own memory and those of its two immediate neighbors on a circular ring. `memory` caps personal archives and neighborhood capacity is three times as large. Distinct decision vectors can survive with identical objective values.

## Example

Run `python examples/algorithms/exam_ringpsoscd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import RingPSOSCD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Store up to four points per particle and share them with the two adjacent particles.
    model = RingPSOSCD(epoch=5, pop_size=14, seed=42, memory=4)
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

[C. Yue, B. Qu, and J. Liang, A multiobjective particle swarm optimizer using ring topology for solving multimodal multiobjective problems,IEEE Transactions on Evolutionary Computation, 2018, 22(5): 805-817](https://doi.org/10.1109/TEVC.2017.2754271).

In Figure 3 the decision-space boundary receives twice its normalized nearest gap. The MATLAB helper applies the objective boundary rule to both spaces. We implement the separate rules, give constant coordinates zero contribution and deduplicate by decision vector. Following the paper’s pseudocode we rebuild neighborhoods from current personal archives after each move. This includes the final offspring, which can be missing from the snapshot’s last neighborhood output.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ringpsoscd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ringpsoscd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ringpsoscd.py) · [Catalogue](index.md)
