# SGEA

**Combine steady-state updates and generational elitism in changing environments.** Use `advance(problem, epoch)` to reset at zero and update once per epoch. `probe` controls the sampled fraction. After detection the algorithm reevaluates a spread-out half and moves the rest using centroid displacement and noise. `snapshots` stores each preceding population.

## Example

Run `python examples/algorithms/exam_sgea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SGEA, FloatVar, Problem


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
    # Check 20% of the current population before each set of steady-state trials.
    model = SGEA(epoch=8, pop_size=20, seed=42, advance=advance, probe=0.2)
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

[S. Jiang and S. Yang, A steady-state and generational evolutionary algorithm for dynamic multiobjective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(1): 65-82](https://doi.org/10.1109/TEVC.2016.2574621).

The implementation keeps the supplied per-trial strength selection and end-of-generation merge. It uses a zero direction if retained and elite centroids coincide. Detection is at generation boundaries, so the environment should remain fixed during a generation. Results contain only the final environment and the archive is rebuilt after changes.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sgea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sgea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sgea.py) · [Catalogue](index.md)
