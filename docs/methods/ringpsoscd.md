# MO_Ring_PSO_SCD

**Maintain personal and ring archives using crowding in two spaces.** Each particle learns from its own memory and those of its two immediate neighbors on a circular ring. `memory` caps personal archives and neighborhood capacity is three times as large. Distinct decision vectors can survive with identical objective values.

## Example

```python
from metamoo import RingPSOSCD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = RingPSOSCD(epoch=5, pop_size=14, seed=42, memory=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[C. Yue, B. Qu, and J. Liang, A multiobjective particle swarm optimizer using ring topology for solving multimodal multiobjective problems,IEEE Transactions on Evolutionary Computation, 2018, 22(5): 805-817](https://doi.org/10.1109/TEVC.2017.2754271).

In Figure 3 the decision-space boundary receives twice its normalized nearest gap. The MATLAB helper applies the objective boundary rule to both spaces. We implement the separate rules, give constant coordinates zero contribution and deduplicate by decision vector. Following the paper’s pseudocode we rebuild neighborhoods from current personal archives after each move. This includes the final offspring, which can be missing from the snapshot’s last neighborhood output.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ringpsoscd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ringpsoscd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ringpsoscd.py) · [Catalogue](index.md)
