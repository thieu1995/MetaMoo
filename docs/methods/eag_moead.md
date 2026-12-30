# EAG-MOEA-D

**Credit subproblems whose offspring enter an external population.** A fixed-size external population competes by Pareto rank and crowding. The separate working population uses weighted sums. `learning_period` controls the history of admissions and `best_front` exposes the nondominated members of the external population. Choose variation operators for the decision encoding.

## Example

```python
import numpy as np

from metamoo import EAGMOEAD, BinaryVar, Problem, UniformFlipMutator


def build():
    bits = BinaryVar(n_vars=8)
    cost = np.array([4, 1, 6, 2, 7, 5, 6, 1])
    benefit = np.array([4, 3, 5, 4, 9, 8, 6, 3])

    def objectives(x):
        selected = bits.decode(x)
        return cost @ selected, -(benefit @ selected)

    task = Problem(bits, objectives=objectives)
    mutation = UniformFlipMutator(lb=bits.lb, ub=bits.ub, mutation_rate=0.5)
    return task, EAGMOEAD(epoch=10, pop_size=24, n_neighbors=5, seed=42, mutator=mutation)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    for agent in solver.best_front[:5]:
        print("Cost", agent.objectives[0], "Benefit", -agent.objectives[1])
```

## Reference and implementation review

[X. Cai, Y. Li, Z. Fan, and Q. Zhang, An external archive guided multiobjective evolutionary algorithm based on decomposition for combinatorial optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 508-523](https://imagelab.stu.edu.cn/upload/files/2017070309291191.pdf).

The authors’ description confirms allocation by contribution to the external population. The neighborhood update and smoothing constants follow the MATLAB implementation. Its rolling buffer skips writes on unsuccessful generations, retaining obsolete credit. Here every epoch writes a full count vector, including zero successes. The example uses a binary portfolio and explicitly decodes the decisions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/eag_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_eag_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_eag_moead.py) · [Catalogue](index.md)
