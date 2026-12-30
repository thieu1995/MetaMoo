# MSKEA

**Combine single-coordinate probes, front variation and elite mask votes in stages.** MSKEA starts with prior ranks and current variation, then mixes in statistical voting and finally uses votes alone. `probes` sets the number of initial passes over all variables. Inspect `votes` for per-coordinate elite activity.

## Example

Run `python examples/algorithms/exam_mskea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MSKEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use one probe per coordinate for a short run. Increase probes to strengthen the initial
    # ranking of decision variables.
    model = MSKEA(epoch=8, pop_size=24, seed=42, probes=1)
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

[Z. Ding, L. Chen, D. Sun, and X. Zhang, A multi-stage knowledge-guided evolutionary algorithm for large-scale sparse multi-objective optimization problems, Swarm and Evolutionary Computation, 2022, 73: 101119](https://doi.org/10.1016/j.swevo.2022.101119).

The paper describes accumulated elite voting. The supplied recurrence remembers only the preceding front size, so this version tracks the cumulative number of elite observations. It retains the two 0.618-based transitions, normalizes the relative prior to avoid overflow and uses constrained sorting for the probes and environmental selection. Progress includes the initial probes.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mskea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mskea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mskea.py) · [Catalogue](index.md)
