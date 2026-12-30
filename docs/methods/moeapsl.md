# MOEA-PSL

**Learning sparse Pareto sets in latent spaces.** A restricted Boltzmann machine models activity masks and a denoising autoencoder models continuous values. Surviving offspring adjust the probability `rho` of latent crossover. Every variable's range must contain zero.

## Example

Run `python examples/algorithms/exam_moeapsl.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEAPSL, FloatVar, Problem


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

    # Use training to set how many passes fit the latent models in each generation. Inactive
    # coordinates evaluate at zero.
    model = MOEAPSL(epoch=5, pop_size=24, seed=42, training=10)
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

[Y. Tian, C. Lu, X. Zhang, K. C. Tan, and Y. Jin, Solving large-scale multi-objective optimization problems with sparse optimal solutions via unsupervised neural networks, IEEE Transactions on Cybernetics, 2021, 51(6): 3115-3128](https://doi.org/10.1109/TCYB.2020.2979930).

The reference separates variable supports from latent decisions and learns only the changing mask columns. We train with minibatch-free CD-1 and a standardized denoising network using Adam. Bounded SBX works in latent coordinates and direct coordinates. Each child chooses its route independently, so odd population sizes are supported.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moeapsl.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moeapsl.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moeapsl.py) · [Catalogue](index.md)
