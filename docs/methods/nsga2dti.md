# NSGA-II-DTI

**Optimize mean effective objectives over perturbations of each design.** Deb and Gupta’s type I robustness criterion uses expected performance near a design. `radius` is a scalar or coordinate-wise half-width as a fraction of each variable range. `samples` counts probes per design. `pop` and `best_front` report means in objective units. `nominal` holds the corresponding unperturbed population.

## Example

```python
from metamoo import NSGA2DTI, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    model = NSGA2DTI(epoch=3, pop_size=14, seed=42, samples=6, radius=0.02)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[K. Deb and H. Gupta, Introducing robustness in multi-objective optimization, Evolutionary Computation, 2006, 14(4): 463-494](https://doi.org/10.1162/evco.2006.14.4.463).

The supplied NSGA-II-DTI calls a problem-specific perturbation function outside its folder. We provide Latin hypercube sampling inside the intersection of a bounded neighborhood and the decision box. The means of signed residuals are taken before the violation test, as in the MATLAB helper. Each nominal evaluation and every probe is charged once, and retained parents keep their estimates.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga2dti.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga2dti.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga2dti.py) · [Catalogue](index.md)
