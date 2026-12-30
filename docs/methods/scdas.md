# S-CDAS

**Refine each Pareto layer using self-controlled dominance areas.** For each candidate, compare its perpendicular distance to each coordinate axis relative to the remaining distance to a point beyond that axis maximum. A smaller ratio on every axis adds one dominance vote. Lower vote counts are better. Crowding resolves ties.

## Example

```python
from metamoo import SCDAS
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = SCDAS(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[H. Sato, H. E. Aguirre, and K. Tanaka, Self-controlling dominance area of solutions in evolutionary many-objective optimization, Proceedings of the Asia-Pacific Conference on Simulated Evolution and Learning, 2010, 455-465](https://doi.org/10.1007/978-3-642-17298-4_49).

The publication motivates solution-specific dominance areas without a user-supplied angle. MATLAB sets the axis offset to 0.01 and uses a trigonometric projection. Expanding the sine addition formula gives a comparison of perpendicular distance divided by axial gap. We use this equivalent comparison directly and its continuous extension at axis hits. Each original front is subdivided independently.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/scdas.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_scdas.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_scdas.py) · [Catalogue](index.md)
