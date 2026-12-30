# NSGA-II-conflict

**Cycle between global selection and objective subspaces formed by correlation conflict.** `groups` sets the number of disjoint objective subsets and `cycles` the requested number of global and partitioned phases. Each subspace selects a share of survivors and mates within its own pool. A design can represent more than one group.

## Example

```python
from metamoo import ConflictNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = ConflictNSGA2(epoch=8, pop_size=24, seed=42, groups=2, cycles=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[A. L. Jaimes, C. A. Coello Coello, H. Aguirre, and K. Tanaka, Objective space partitioning using conflict information for solving many-objective problems, Information Sciences, 2014, 268: 305-327](https://doi.org/10.1016/j.ins.2014.02.002).

The article describes independent ranking and mating within subspaces. MATLAB replaces each column of the conflict matrix by a maximum and then minimizes a sorted index. That loses pairwise conflict information. Our explicit grouping rule favors mutually conflicting objectives by greedy maximin dissimilarity on the current front. We balance uneven groups, use neutral correlation for flat columns and reserve at least one global step per cycle. This grouping heuristic is an implementation choice.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/conflictnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_conflictnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_conflictnsga2.py) · [Catalogue](index.md)
