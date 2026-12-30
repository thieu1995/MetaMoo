# MOEA-D-DE

**Differential trials with local or global bounded replacement.** For each target, select two distinct donor indices uniformly in its neighborhood with probability `delta=0.9`, otherwise in the population. Add a scaled difference (`scale=0.5`) on coordinates selected with `cr=1`. Polynomial mutation uses `eta=20` and probability 1/d by default. An accepted trial replaces at most `max_replacements=2` incumbents. One sweep costs N evaluations.

## Example

```python
from metamoo import MOEADDE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADDE(epoch=5, pop_size=24, seed=42, n_neighbors=5, delta=0.9, max_replacements=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[H. Li and Q. Zhang, Multiobjective optimization problems with complicated Pareto sets, MOEA/D and NSGA-II, IEEE Transactions on Evolutionary Computation, 2009, 13(2): 284-302](https://repository.essex.ac.uk/1973/).

Li and Zhang's Steps 2.1–2.5 use the target as the DE base, add mutation, then randomly reset invalid coordinates. The MATLAB operator clips before bounded mutation. The Python default follows the paper's mutation and random reset. A supplied repairer overrides the reset, and a supplied mutator overrides polynomial perturbation. As in the snapshot the donor set can contain the target.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_de.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_de.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_de.py) · [Catalogue](index.md)
