# SIBEA

**Iteratively remove the least valuable indicator contributor at the worst dominance rank.** Mating is random. The default indicator is unweighted hypervolume with a reference margin of 0.1. A callable `indicator(front)` may return any larger-is-better set score. Above three objectives the default estimates exclusive contributions with `samples` common random sites. One generation evaluates N offspring.

## Example

```python
from metamoo import SIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SIBEA(epoch=5, pop_size=24, seed=42, margin=0.1)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[E. Zitzler, D. Brockhoff, and L. Thiele, The hypervolume indicator revisited: On the design of Pareto-compliant indicators via weighted integration, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2007, 862-876](https://eckartzitzler.ch/img/publications/zbt2007a.pdf).

Section 4 of the paper ranks by the number of dominators and recomputes loss after every deletion. The supplied code uses nondomination levels and sorts losses just once. We follow the repeated deletion and random tie rule. Because removing a maximum-rank point cannot remove a dominator of a surviving point, complete lower ranks can be retained directly.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sibea.py) · [Catalogue](index.md)
