# MSKEA

**Combine single-coordinate probes, front variation and elite mask votes in stages.** MSKEA starts with prior ranks and current variation, then mixes in statistical voting and finally uses votes alone. `probes` sets the number of initial passes over all variables. Inspect `votes` for per-coordinate elite activity.

## Example

Run `python examples/algorithms/exam_mskea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MSKEA, FloatVar, Problem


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

    # Use one probe per coordinate for a short run. Increase probes to strengthen the initial
    # ranking of decision variables.
    model = MSKEA(epoch=8, pop_size=24, seed=42, probes=1)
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

[Z. Ding, L. Chen, D. Sun, and X. Zhang, A multi-stage knowledge-guided evolutionary algorithm for large-scale sparse multi-objective optimization problems, Swarm and Evolutionary Computation, 2022, 73: 101119](https://doi.org/10.1016/j.swevo.2022.101119).

The paper describes accumulated elite voting. The supplied recurrence remembers only the preceding front size, so this version tracks the cumulative number of elite observations. It retains the two 0.618-based transitions, normalizes the relative prior to avoid overflow and uses constrained sorting for the probes and environmental selection. Progress includes the initial probes.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mskea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mskea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mskea.py) · [Catalogue](index.md)
