# SMPSO

**Constrict particle speeds and limit each component to half its search range.** `mutation_fraction` is the probability of applying bounded polynomial mutation to a particle. The polynomial operator then changes coordinates independently with probability 1/d. Leaders win binary crowding tournaments in the external archive.

## Example

```python
from metamoo import SMPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SMPSO(epoch=5, pop_size=24, seed=42, mutation_fraction=0.15)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[A. J. Nebro, J. J. Durillo, J. Garcia-Nieto, C. A. Coello Coello, F. Luna, and E. Alba, SMPSO: A new PSO-based metaheuristic for multi-objective optimization, Proceedings of the IEEE Symposium on Computational Intelligence in Multi-Criteria Decision-Making, 2009, 66-73](https://idus.us.es/bitstream/handle/11441/109002/SMPSO%2C%20A%20new%20PSO-based%20metaheuristic.pdf?sequence=1).

The snapshot implements the paper’s constriction and half-range cap, including 0.001 boundary damping and a 15% mutation gate. We retain its positive constriction magnitude, independent particle gates and preference for a new personal best on incomparable costs. MetaMoo collapses duplicate objective vectors in the repository and considers feasibility.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smpso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smpso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smpso.py) · [Catalogue](index.md)
