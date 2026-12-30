# Two_Arch2

**Couple an indicator archive with a Pareto archive spread by fractional distances.** `capacity` bounds the convergence archive and defaults to `pop_size`. The diversity archive retains the extrema, then adds farthest points with exponent `p` (default 1/M). Each epoch evaluates N crossover offspring and N independent mutations. `best_front` represents diversity.

## Example

```python
from metamoo import TwoArch2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = TwoArch2(epoch=5, pop_size=24, seed=42, capacity=18)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[H. Wang, L. Jiao, and X. Yao, Two_Arch2: An improved two-archive algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 524-541](https://doi.org/10.1109/TEVC.2014.2350987).

The paper separates convergence and diversity into two archives. The MATLAB convergence update normalizes contributions by destination column at initialization but by deleted row during removal. We retain column normalization throughout. Fractional distance comparisons omit the monotone final root. We generate exactly N children per operator, including for odd N.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/twoarch2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_twoarch2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_twoarch2.py) · [Catalogue](index.md)
