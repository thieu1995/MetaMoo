# EMCMO

**Transfer parents or offspring according to cross-task survival.** `warmup` sets the initial evaluation fraction with random mating and shared offspring. Afterward, constrained and unconstrained tasks independently test whether parents or children from the other task survive more often. `transfer_scores` records the difference in those rates for each adaptive epoch. Initialization uses 2N evaluations, then N per epoch.

## Example

```python
from metamoo import EMCMO, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, EMCMO(epoch=10, pop_size=25, seed=42, warmup=0.2)


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[K. Qiao, K. Yu, B. Qu, J. Liang, H. Song, and C. Yue. An evolutionary multitasking optimization framework for constrained multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2022, 26(2): 263-277](https://doi.org/10.1109/TEVC.2022.3145582).

The IEEE abstract confirms the original and objective-only tasks. The snapshot tests donor survival under the recipient’s selection rule but hard-codes denominators 100 and 50. MetaMoo uses actual parent and offspring counts, and both transfers read the same pre-update populations. This prevents one task using the other’s just-updated parents. The variation is genetic as in the supplied code.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/emcmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_emcmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_emcmo.py) · [Catalogue](index.md)
