# MOEA-PSL

**Learning sparse Pareto sets in latent spaces.** A restricted Boltzmann machine models activity masks and a denoising autoencoder models continuous values. Surviving offspring adjust the probability `rho` of latent crossover. Every variable's range must contain zero.

## Example

Run `python examples/algorithms/exam_moeapsl.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEAPSL
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use training to set how many passes fit the latent models in each generation. Inactive
    # coordinates evaluate at zero.
    model = MOEAPSL(epoch=5, pop_size=24, seed=42, training=10)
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

[Y. Tian, C. Lu, X. Zhang, K. C. Tan, and Y. Jin, Solving large-scale multi-objective optimization problems with sparse optimal solutions via unsupervised neural networks, IEEE Transactions on Cybernetics, 2021, 51(6): 3115-3128](https://doi.org/10.1109/TCYB.2020.2979930).

The reference separates variable supports from latent decisions and learns only the changing mask columns. We train with minibatch-free CD-1 and a standardized denoising network using Adam. Bounded SBX works in latent coordinates and direct coordinates. Each child chooses its route independently, so odd population sizes are supported.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeapsl.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeapsl.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeapsl.py) · [Catalogue](index.md)
