# t-DEA

**Rank candidates within reference clusters using theta dominance.** Pareto sorting first limits the pool. Each candidate is then assigned to its closest reference line and ranked by projection plus `theta` times perpendicular distance. One member from each cluster enters each theta front. The splitting theta front is sampled uniformly.

## Example

```python
from metamoo import ThetaDEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = ThetaDEA(epoch=5, pop_size=24, seed=42, theta=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Yuan, H. Xu, B. Wang, and X. Yao, A new dominance relation-based evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2016, 20(1): 16-37](https://pure-oai.bham.ac.uk/ws/files/29696727/Yuan_et_al_New_Dominance_Relation_Based_IEEE_Transactions_Evolutionary_Computation.pdf).

The normalization, extreme-axis penalty of one million and random final-front tie break agree with the authors’ algorithm. MetaMoo shares the guarded intercept fit with NSGA-III, tracks the preceding scale and uses vector projections instead of cosine division at zero. Set `ref_dirs` to specify the simplex design.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/theta_dea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_theta_dea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_theta_dea.py) · [Catalogue](index.md)
