# DCNSGA-III

**Tighten a separate dynamic boundary for each constraint.** Use `cp` to control the boundary decay. Larger values keep the early search relaxed for longer. Mating uses excess violation above current boundaries. When enough points pass, nondominated sorting appends average normalized violation as an objective and NSGA-III niching operates in the original objective space.

## Example

```python
from metamoo import DCNSGA3, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, DCNSGA3(epoch=6, pop_size=28, seed=42, cp=5)


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
```

## Reference and implementation review

[R. Jiao, S. Zeng, C. Li, S. Yang, and Y. S. Ong, Handling constrained many-objective optimization problems via problem transformation, IEEE Transactions on Cybernetics, 2021, 51(10): 4834-4847](https://doi.org/10.1109/TCYB.2020.3031642).

The paper abstract describes dynamic problem transformation for crossing infeasible regions. MATLAB supplies the exponential schedule and the two selection cases. We evaluate it in terms of epoch fraction to avoid an ill-conditioned intermediate division, set the final boundary exactly to zero and use MetaMoo’s guarded hyperplane fit. A constraint with no initial violation gets a unit scale as in the snapshot.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dcnsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dcnsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dcnsga3.py) · [Catalogue](index.md)
