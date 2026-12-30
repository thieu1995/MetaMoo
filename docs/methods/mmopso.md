# MMOPSO

**Alternate decomposition guides and random archive guides with genetic search.** `local_probability` is the probability of picking the minimum-PBI guide for a particle’s direction. The second search stage pairs each archive member with a mate from the less crowded half. The archive is available in `best_front`.

## Example

Run `python examples/algorithms/exam_mmopso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use the closest decomposition guide with probability 0.7 and a random guide otherwise.
    model = MMOPSO(epoch=5, pop_size=24, seed=42, local_probability=0.7)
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

[Q. Lin, J. Li, Z. Du, J. Chen, and Z. Ming, A novel multi-objective particle swarm optimization with multiple search strategies, European Journal of Operational Research, 2015, 247(3): 732-744](https://doi.org/10.1016/j.ejor.2015.06.071).

The paper assigns particles to scalar subproblems and combines multiple searches. The supplied implementation samples the global guide with `size(Archive,1)`. For a row of solutions that expression always returns one. We sample all archive positions uniformly. PBI distances use an explicit perpendicular residual to avoid square roots of negative roundoff. The initial direction classification and motion coefficients follow the snapshot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mmopso.py) · [Catalogue](index.md)
