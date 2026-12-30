# NNIA

**Clone sparsely surrounded nondominated solutions in proportion to crowding.** `active` limits the number of antibodies used for cloning. `clones` is the nominal clone count. Each positive quota is rounded up separately, so the number of real evaluations per generation may exceed this target. The dominant population can be smaller than `pop_size`.

## Example

```python
from metamoo import NNIA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = NNIA(epoch=5, pop_size=24, seed=42, active=8, clones=24)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Gong, L. Jiao, H. Du, and L. Bo, Multiobjective immune algorithm with nondominated neighbor-based selection, Evolutionary Computation, 2008, 16(2): 225-255](https://doi.org/10.1162/evco.2008.16.2.225).

Equation 11 and section 3.1 prescribe ceiling quotas and twice the largest interior crowding distance for boundaries. MATLAB applies this rule, with uniform weights for all-infinite crowding. We include a fallback for zero total distance as well. Each clone mates with a random active antibody, with mutation independent of fitness.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nnia.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nnia.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nnia.py) · [Catalogue](index.md)
