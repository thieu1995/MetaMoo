# I-SIBEA

**Steer hypervolume selection with accepted and rejected trade-offs.** Supply `choose(front)` returning an index into the raw objective matrix at each interaction. The default chooses the smallest weighted maximum shortfall from the current ideal, using `point` as positive scales. `interactions` controls the update frequency. The example runs without a human in the loop.

## Example

```python
from metamoo import ISIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = ISIBEA(epoch=5, pop_size=14, seed=42, point=[0.6, 0.3], interactions=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[T. Chugh, K. Sindhya, J. Hakanen, and K. Miettinen, An interactive simple indicator-based evolutionary algorithm (I-SIBEA) for multiobjective optimization problems, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2015, 277-291](https://doi.org/10.1007/978-3-319-15934-8_19).

The paper elicits preferred and nonpreferred solutions. We use one preferred point per interaction, matching the snapshot’s simulated decision maker. Its MATLAB volume routine indexes weights by sorted slice number, losing the association with objective regions. Here exclusive volume excludes boxes worse than rejected points and receives extra weight inside the preferred box. We use exact integration through three objectives and seeded sampling above three. With no rejected point the weighting stays neutral.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/isibea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_isibea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_isibea.py) · [Catalogue](index.md)
