# DNSGA-II

**Detect environmental changes and restart a fraction of NSGA-II.** Pass `advance(problem, epoch)` to set the environment, including epoch zero. A random `probe` fraction checks for changed objectives or constraints. Set `response` to `random` for fresh solutions or `mutation` for perturbations. `fraction` controls how many are replaced. `changes` records detection epochs.

## Example

Run `python examples/algorithms/exam_dnsga2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DNSGA2, FloatVar, Problem


def build():
    """Build a repeatable schedule and a solver that checks for changes."""
    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0]))
    problem.target = 0.2

    def advance(task, epoch):
        # Epoch zero resets the schedule even when solve() is called a second time.
        task.target = 0.2 if (epoch // 3) % 2 == 0 else 0.8

    def objectives(x):
        # The first control trades cost for output. The second tracks the changing target.
        penalty = (x[1] - problem.target) ** 2
        return x[0] + penalty, 1 - x[0] + penalty

    problem.objectives = objectives
    # Refresh one fifth of the population by mutation after each detected change.
    model = DNSGA2(epoch=8, pop_size=20, seed=42, advance=advance, response="mutation", fraction=0.2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Compare the final controls only to the most recent target.
    print("Change detected at epochs", solver.changes)
    print("Objective evaluations including checks", solver.nfe_counter)
    print("Final target", task.target)
    print(
        "Mean tracking error",
        sum(abs(a.solution[1] - task.target) for a in solver.best_front) / len(solver.best_front),
    )
```

## Reference and implementation review

[K. Deb, U. Bhaskara Rao N., and S. Karthik, Dynamic multi-objective optimization and decision-making using modified NSGA-II: A case study on hydro-thermal power scheduling, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2007, 803-817](https://doi.org/10.1007/978-3-540-70928-2_60).

Deb et al. discuss both random and mutated immigrants. The supplied implementation concatenates old populations with current ones at termination. Python saves older observations in `snapshots` and reports the latest environment separately. All detection and response evaluations count. This method is distinct from `DynamicNSGA2`, which changes population size.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dnsga2.py) · [Catalogue](index.md)
