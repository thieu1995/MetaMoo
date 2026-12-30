# MOEA-D-DQN

**Learn operator values with experience replay and a target network.** The state combines the current decision vector and subproblem weights. The four actions are SBX, generation-dependent crossover, DE with one difference, and DE with two. The default hidden widths are `(128, 256, 128, 64, 32)`. The small example reduces widths to limit CPU work. Use a population and neighborhood of at least five. NumPy handles training without a deep learning dependency.

## Example

Run `python examples/algorithms/exam_moead_dqn.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADDQN, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Use a small two-layer network and eight experiences per training batch for this short run.
    model = MOEADDQN(epoch=3, pop_size=20, seed=42, hidden=(32, 16), batch_size=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[Y. Tian, X. Li, H. Ma, X. Zhang, K. C. Tan, and Y. Jin, Deep reinforcement learning based adaptive operator selection for evolutionary multi-objective optimization, IEEE Transactions on Emerging Topics in Computational Intelligence, 2023, 7(4): 1051-1064](https://doi.org/10.1109/TETCI.2022.3146882).

The supplied DQN stores successor states but trains against immediate rewards with SGD and logs only replacements. We follow equations 2–6 and Algorithms 1–3 of the [authors' manuscript](https://www.researchgate.net/publication/357676903_Deep_Reinforcement_Learning_Based_Adaptive_Operator_Selection_for_Evolutionary_Multi-Objective_Optimization). We use Adam, replay including failures, a target copy every ten updates and strict, capped neighborhood replacement with multiplicative Tchebycheff. The discount (0.9), shifted roulette probabilities for negative Q values and replay warm-up of one batch are implementation choices.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moead_dqn.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moead_dqn.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moead_dqn.py) · [Catalogue](index.md)
