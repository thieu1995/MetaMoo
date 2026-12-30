# MOEA-D-PaS

**Choose an Lp scalarization separately for each direction.** The exponent starts at one. At the end of each sweep, the probability of reconsidering it decreases linearly towards zero. The candidate exponents in `powers` may include infinity for the Chebyshev limit. `model.p` stores the current choice for each direction.

## Example

```python
from metamoo import MOEADPaS
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADPaS(epoch=5, pop_size=24, seed=42, powers=(1, 2, 4, 8, float("inf")))
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[R. Wang, Q. Zhang, and T. Zhang, Decomposition-based algorithms using Pareto adaptive scalarizing methods, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 821-837](https://doi.org/10.1109/TEVC.2016.2521175).

The authors’ abstract confirms adaptation across the Lp family. Exponent trials, perpendicular-distance selection and the decreasing schedule are based on the MATLAB source. That loop holds the ideal fixed over an entire sweep, so better children can give negative bases and invalid odd roots. We update the ideal before comparison, use scaled absolute norms and give flat objectives a unit denominator.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_pas.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_pas.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_pas.py) · [Catalogue](index.md)
