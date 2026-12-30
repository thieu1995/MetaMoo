# MOEA-D-STM

**Match subproblems and candidate solutions using two preference orders.** Each epoch has five batches of DE offspring. Each batch covers the extreme directions and fills the remaining allocation by utility tournaments. Use at least three neighbors for the three distinct parents. The returned archive also considers unmatched offspring.

## Example

Run `python examples/algorithms/exam_moead_stm.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADSTM
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use five neighbors for mating. Stable matching assigns survivors to subproblems.
    model = MOEADSTM(epoch=5, pop_size=30, seed=42, n_neighbors=5)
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

[K. Li, Q. Zhang, S. Kwong, M. Li, and R. Wang, Stable matching-based selection in evolutionary multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2014, 18(6): 909-923](https://colalab.ai/publications/LiZKLW14.pdf).

The MATLAB selection agrees with equations 5–7 and Algorithm 3 on the two preference orders. It can draw three parents from a neighborhood of size two, and its utility update depends on a rounded evaluation count. MetaMoo enforces the sample size, updates utility on a subgeneration clock and resolves tied offers in queue order. Like the supplied code it defaults to inverse Tchebycheff and uses the preceding population to estimate the nadir. Zero ranges have unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_stm.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_stm.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_stm.py) · [Catalogue](index.md)
