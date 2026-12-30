# MOEA-D-STM

**Match subproblems and candidate solutions using two preference orders.** Each epoch has five batches of DE offspring. Each batch covers the extreme directions and fills the remaining allocation by utility tournaments. Use at least three neighbors for the three distinct parents. The returned archive also considers unmatched offspring.

## Example

```python
from metamoo import MOEADSTM
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADSTM(epoch=5, pop_size=30, seed=42, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[K. Li, Q. Zhang, S. Kwong, M. Li, and R. Wang, Stable matching-based selection in evolutionary multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2014, 18(6): 909-923](https://colalab.ai/publications/LiZKLW14.pdf).

The MATLAB selection agrees with equations 5–7 and Algorithm 3 on the two preference orders. It can draw three parents from a neighborhood of size two, and its utility update depends on a rounded evaluation count. MetaMoo enforces the sample size, updates utility on a subgeneration clock and resolves tied offers in queue order. Like the supplied code it defaults to inverse Tchebycheff and uses the preceding population to estimate the nadir. Zero ranges have unit scale.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_stm.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_stm.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_stm.py) · [Catalogue](index.md)
