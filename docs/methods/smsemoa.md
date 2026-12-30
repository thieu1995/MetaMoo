# SMS-EMOA

**Delete the smallest exclusive hypervolume contributor on the worst front.** Each epoch inserts N children one by one. For two objectives the default protects unique end points when an interior point exists. With `protect_extremes=False` all members compete using a finite reference. Contributions are exact through three objectives, then estimated with `samples` common random points.

## Example

```python
from metamoo import SMSEMOA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SMSEMOA(epoch=5, pop_size=24, seed=42, protect_extremes=True)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Emmerich, N. Beume, and B. Naujoks, An EMO algorithm using the hypervolume measure as selection criterion, Proceedings of the International Conference on Evolutionary Multi-Criterion Optimization, 2005, 62-76](https://doi.org/10.1007/978-3-540-31880-4_5).

The 2005 paper and [2007 journal article](https://doi.org/10.1016/j.ejor.2006.08.008) motivate steady-state S-metric selection. We use the last-front rule and two-dimensional endpoint protection of the snapshot. Its incremental ranking can treat equal objectives as dominance. We recompute ranks, reject duplicate vectors first and add a strictly positive reference margin. Unlike the MATLAB sampling branch we compute three-dimensional contributions exactly.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smsemoa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smsemoa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smsemoa.py) · [Catalogue](index.md)
