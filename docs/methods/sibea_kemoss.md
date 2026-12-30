# SIBEA-kEMOSS

**Periodically select a small objective subset for SIBEA.** Every `period` epochs, starting at the first, greedily select `k` objectives by minimizing the worst additive dominance error. `objective_set` holds zero-based indices. Full objective values and final Pareto ranks remain available. Use comparable objective scales since additive error depends on units.

## Example

```python
from metamoo import SIBEAkEMOSS
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = SIBEAkEMOSS(epoch=5, pop_size=24, seed=42, k=2, period=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[D. Brockhoff and E. Zitzler, Improving hypervolume-based multiobjective evolutionary algorithms by using objective reduction methods, Proceedings of the IEEE Congress on Evolutionary Computation, 2007, 2086-2093](https://doi.org/10.1109/CEC.2007.4424730).

Algorithm 1 of the CEC paper minimizes delta over candidate additions, matching the supplied reduction logic. The snapshot computes hypervolume loss once on a reduced splitting front. MetaMoo applies SIBEA’s iterative loss update in the selected subspace. Reusing a weak dominance mask avoids rebuilding each candidate’s full comparison tensor.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sibea_kemoss.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sibea_kemoss.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sibea_kemoss.py) · [Catalogue](index.md)
