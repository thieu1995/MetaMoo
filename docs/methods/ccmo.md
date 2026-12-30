# CCMO

**Coevolve constrained and unconstrained populations with shared offspring.** `pop` solves the constrained problem and `helper` ignores violation for selection. Both produce offspring from their own parents. The joint offspring pool competes in both environments. Initialization costs 2N evaluations, then each GA epoch uses N evaluations and DE uses 2N.

## Example

```python
from metamoo import CCMO, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, CCMO(epoch=6, pop_size=28, seed=42, variation="ga")


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[Y. Tian, T. Zhang, J. Xiao, X. Zhang, and Y. Jin, A coevolutionary framework for constrained multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2021, 25(1): 102-116](https://doi.org/10.1109/TEVC.2020.3004012).

Algorithm 1 supports weak cooperation through offspring sharing only. The MATLAB helpers implement SPEA2 strength, density and iterative truncation. Constraint violation precedes dominance in the main population, including an objective comparison at equal violation. MetaMoo retains the two evaluation schedules and gives the odd extra GA evaluation to the main population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ccmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ccmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ccmo.py) · [Catalogue](index.md)
