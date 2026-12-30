# SMPSO

**Constrict particle speeds and limit each component to half its search range.** `mutation_fraction` is the probability of applying bounded polynomial mutation to a particle. The polynomial operator then changes coordinates independently with probability 1/d. Leaders win binary crowding tournaments in the external archive.

## Example

Run `python examples/algorithms/exam_smpso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SMPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Each particle has a 15% chance of entering polynomial mutation after its speed-limited move.
    model = SMPSO(epoch=5, pop_size=24, seed=42, mutation_fraction=0.15)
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

[A. J. Nebro, J. J. Durillo, J. Garcia-Nieto, C. A. Coello Coello, F. Luna, and E. Alba, SMPSO: A new PSO-based metaheuristic for multi-objective optimization, Proceedings of the IEEE Symposium on Computational Intelligence in Multi-Criteria Decision-Making, 2009, 66-73](https://idus.us.es/bitstream/handle/11441/109002/SMPSO%2C%20A%20new%20PSO-based%20metaheuristic.pdf?sequence=1).

The snapshot implements the paper’s constriction and half-range cap, including 0.001 boundary damping and a 15% mutation gate. We retain its positive constriction magnitude, independent particle gates and preference for a new personal best on incomparable costs. MetaMoo collapses duplicate objective vectors in the repository and considers feasibility.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smpso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smpso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smpso.py) · [Catalogue](index.md)
