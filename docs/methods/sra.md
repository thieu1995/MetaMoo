# SRA

**Stochastically rank solutions by additive epsilon and shift-based density.** At each adjacent comparison a probability `pc` chooses the convergence indicator. When `pc=None`, each epoch draws the probability uniformly between 0.4 and 0.6. The ranking stops after a sweep without swaps or N passes. Use comparable objective scales for raw epsilon differences.

## Example

```python
from metamoo import SRA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = SRA(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[B. Li, K. Tang, J. Li, and X. Yao, Stochastic ranking algorithm for many-objective optimization based on multiple indicators, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 924-938](https://doi.org/10.1109/TEVC.2016.2549267).

Equation 5 explicitly restricts shifted distances to preceding indices, matching the triangular MATLAB loop. The first point therefore has infinite predecessor distance. We compute the additive indicator in the log domain to avoid overflow and preserve the raw scale. This is the baseline SRA, without the paper’s optional direction-based archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sra.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sra.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sra.py) · [Catalogue](index.md)
