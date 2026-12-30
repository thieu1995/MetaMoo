# MOEA-D-DQN

**Learn operator values with experience replay and a target network.** The state combines the current decision vector and subproblem weights. The four actions are SBX, generation-dependent crossover, DE with one difference, and DE with two. The default hidden widths are `(128, 256, 128, 64, 32)`. The small example reduces widths to limit CPU work. Use a population and neighborhood of at least five. NumPy handles training without a deep learning dependency.

## Example

Run `python examples/algorithms/exam_moead_dqn.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDQN
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use a small two-layer network and eight experiences per training batch for this short run.
    model = MOEADDQN(epoch=3, pop_size=20, seed=42, hidden=(32, 16), batch_size=8)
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

[Y. Tian, X. Li, H. Ma, X. Zhang, K. C. Tan, and Y. Jin, Deep reinforcement learning based adaptive operator selection for evolutionary multi-objective optimization, IEEE Transactions on Emerging Topics in Computational Intelligence, 2023, 7(4): 1051-1064](https://doi.org/10.1109/TETCI.2022.3146882).

The supplied DQN stores successor states but trains against immediate rewards with SGD and logs only replacements. We follow equations 2–6 and Algorithms 1–3 of the [authors' manuscript](https://www.researchgate.net/publication/357676903_Deep_Reinforcement_Learning_Based_Adaptive_Operator_Selection_for_Evolutionary_Multi-Objective_Optimization). We use Adam, replay including failures, a target copy every ten updates and strict, capped neighborhood replacement with multiplicative Tchebycheff. The discount (0.9), shifted roulette probabilities for negative Q values and replay warm-up of one batch are implementation choices.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dqn.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dqn.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dqn.py) · [Catalogue](index.md)
