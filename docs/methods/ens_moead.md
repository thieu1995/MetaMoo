# ENS-MOEA-D

**Learn a distribution over MOEA/D neighborhood sizes.** Each subproblem draws a size for the epoch. Five allocation rounds count one success per offspring that replaced at least one incumbent. `learning_period` specifies how many epochs inform the next draw. The default pool is 25, 50, 75 and 100, scaled down for populations below 100.

## Example

```python
from metamoo import ENSMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = ENSMOEAD(epoch=5, pop_size=24, seed=42, sizes=(3, 6, 12), learning_period=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[S. Zhao, P. N. Suganthan and Q. Zhang, Decomposition-Based Multiobjective Evolutionary Algorithm With an Ensemble of Neighborhood Sizes, IEEE Transactions on Evolutionary Computation 16(3), 2012, 442–446](https://doi.org/10.1109/TEVC.2011.2166159).

The article metadata and the [CEC tutorial, slides 113–115](https://cec2017.org/files/tutorials/DEET.pdf#page=113) support per-subproblem sampling and success probabilities. MATLAB resets counts at block boundaries and can divide by zero for unused sizes. MetaMoo uses a rolling learning window, uniform fallback if no size succeeded, and a small probability floor. Explicit sizes must fit the population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ens_moead.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ens_moead.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ens_moead.py) · [Catalogue](index.md)
