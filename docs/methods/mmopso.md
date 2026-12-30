# MMOPSO

**Alternate decomposition guides and random archive guides with genetic search.** `local_probability` is the probability of picking the minimum-PBI guide for a particle’s direction. The second search stage pairs each archive member with a mate from the less crowded half. The archive is available in `best_front`.

## Example

```python
from metamoo import MMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MMOPSO(epoch=5, pop_size=24, seed=42, local_probability=0.7)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Q. Lin, J. Li, Z. Du, J. Chen, and Z. Ming, A novel multi-objective particle swarm optimization with multiple search strategies, European Journal of Operational Research, 2015, 247(3): 732-744](https://doi.org/10.1016/j.ejor.2015.06.071).

The paper assigns particles to scalar subproblems and combines multiple searches. The supplied implementation samples the global guide with `size(Archive,1)`. For a row of solutions that expression always returns one. We sample all archive positions uniformly. PBI distances use an explicit perpendicular residual to avoid square roots of negative roundoff. The initial direction classification and motion coefficients follow the snapshot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mmopso.py) · [Catalogue](index.md)
