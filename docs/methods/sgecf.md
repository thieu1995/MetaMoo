# SGECF

**Sparsity-guided elitist coevolution.** Singleton probes rank features. Nested supports and random masks seed SPEA2 survival. Elite masks define a target support size and guide sparser and denser groups towards it from opposite directions.

## Example

Run `python examples/algorithms/exam_sgecf.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SGECF, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each coordinate controls a sensor. Zero turns it off, one runs it at full power.
    # Six locations carry most of the signal. Weak sensors can be left inactive.
    signal = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5] + [0.02] * 24)

    def objectives(x):
        power = x.mean()
        loss = signal @ (1 - x) ** 2 / signal.sum()
        return power, loss

    problem = Problem(FloatVar([0.0] * 30, [1.0] * 30, name="power"), objectives=objectives)

    # One probe sweep plus nested supports costs twice the number of variables before the random
    # population is evaluated.
    model = SGECF(epoch=5, pop_size=24, seed=42, probes=1)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Both costs are fractions. Minimize the larger one to select a compromise.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Active sensor indices", np.flatnonzero(plan.solution > 0))
    print("Power fraction and signal loss", plan.objectives)
```

## Reference and implementation review

[C. Wu, Y. Tian, Y. Zhang, H. Jiang, and X. Zhang, A sparsity-guided elitism co-evolutionary framework for sparse large-scale multi-objective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2023](https://doi.org/10.1109/CEC53210.2023.10253988).

The supplied code requests a cluster count based on the number of elite rows even when many supports have identical sizes. Here clustering is capped by distinct counts. Feature tournaments sample without replacement during support correction. Compact singleton storage avoids holding a dense identity matrix across probe passes.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/sgecf.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_sgecf.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_sgecf.py) · [Catalogue](index.md)
