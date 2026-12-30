# MOEA-D-DQN

**Learn operator values with experience replay and a target network.** The state combines the current decision vector and subproblem weights. The four actions are SBX, generation-dependent crossover, DE with one difference, and DE with two. The default hidden widths are `(128, 256, 128, 64, 32)`. The small example reduces widths to limit CPU work. Use a population and neighborhood of at least five. NumPy handles training without a deep learning dependency.

## Example

```python
from metamoo import MOEADDQN
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADDQN(epoch=3, pop_size=20, seed=42, hidden=(32, 16), batch_size=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Tian, X. Li, H. Ma, X. Zhang, K. C. Tan, and Y. Jin, Deep reinforcement learning based adaptive operator selection for evolutionary multi-objective optimization, IEEE Transactions on Emerging Topics in Computational Intelligence, 2023, 7(4): 1051-1064](https://doi.org/10.1109/TETCI.2022.3146882).

The supplied DQN stores successor states but trains against immediate rewards with SGD and logs only replacements. We follow equations 2–6 and Algorithms 1–3 of the [authors' manuscript](https://www.researchgate.net/publication/357676903_Deep_Reinforcement_Learning_Based_Adaptive_Operator_Selection_for_Evolutionary_Multi-Objective_Optimization). We use Adam, replay including failures, a target copy every ten updates and strict, capped neighborhood replacement with multiplicative Tchebycheff. The discount (0.9), shifted roulette probabilities for negative Q values and replay warm-up of one batch are implementation choices.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_dqn.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_dqn.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_dqn.py) · [Catalogue](index.md)
