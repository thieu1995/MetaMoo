# LERD

**Evolve binary variable partitions as a second optimization problem.** `masks` partitions compete on convergence and the number of selected variables. Each mask uses `samples` probes. `inner` sets binary generations and `warmup` controls initial decomposition sweeps. Each epoch ends with approximately as many decomposition evaluations as spent on analysis and group search.

## Example

Run `python examples/algorithms/exam_lerd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import LERD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use a small number of masks and one inner generation for the demo. Inspect model.masks after
    # solving to see the variable partitions.
    model = LERD(epoch=2, pop_size=12, seed=42, samples=2, partitions=3, inner=1, warmup=2)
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

[C. He, R. Cheng, L. Li, K. C. Tan, and Y. Jin, Large-scale multiobjective optimization via reformulated decision variable analysis, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3213006).

He et al. reformulate variable analysis as two-objective mask search. The supplied binary operator produces twice as many rows as its scoring loop processes. We evaluate both children, count all probes and handle empty masks. Noise is anchored to the lower bound for nonzero decision ranges. MOEA/D weights scale with the current objective range.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lerd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lerd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lerd.py) · [Catalogue](index.md)
