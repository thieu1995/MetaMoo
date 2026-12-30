# SGECF

**Sparsity-guided elitist coevolution.** Singleton probes rank features. Nested supports and random masks seed SPEA2 survival. Elite masks define a target support size and guide sparser and denser groups towards it from opposite directions.

## Example

Run `python examples/algorithms/exam_sgecf.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SGECF
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # One probe sweep plus nested supports costs twice the number of variables before the random
    # population is evaluated.
    model = SGECF(epoch=5, pop_size=24, seed=42, probes=1)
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

[C. Wu, Y. Tian, Y. Zhang, H. Jiang, and X. Zhang, A sparsity-guided elitism co-evolutionary framework for sparse large-scale multi-objective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2023](https://doi.org/10.1109/CEC53210.2023.10253988).

The supplied code requests a cluster count based on the number of elite rows even when many supports have identical sizes. Here clustering is capped by distinct counts. Feature tournaments sample without replacement during support correction. Compact singleton storage avoids holding a dense identity matrix across probe passes.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sgecf.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sgecf.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sgecf.py) · [Catalogue](index.md)
