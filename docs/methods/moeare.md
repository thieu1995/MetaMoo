# MOEA-RE

**Reevaluate perturbed decisions and select robust archive representatives.** `radius` controls independent uniform disturbances as a fraction of each coordinate range. `alpha` filters old records relative to the current sample. `interest` bounds new records per epoch. The final agents carry nominal objectives and `records` stores the noisy observations used for selection.

## Example

Run `python examples/algorithms/exam_moeare.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEARE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use radius=0.02 for disturbances of up to 2% of each variable's range. The evaluation count
    # includes repeated archive probes.
    model = MOEARE(epoch=5, pop_size=24, seed=42, radius=0.02, interest=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[Z. He, G. G. Yen, and J. Lv, Evolutionary multiobjective optimization with robustness enhancement, IEEE Transactions on Evolutionary Computation, 2020, 24(3): 494-507](https://doi.org/10.1109/TEVC.2019.2933444).

The original approach relies on a problem-specific perturbation operator. Here the default is a clipped uniform perturbation on real variables. Override `perturb` for another model. Disturbed scores drive tournaments and survival. Repeated selections of the same archive entry are suppressed in final modal assignment. The final population can have fewer than N distinct representatives.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeare.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeare.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeare.py) · [Catalogue](index.md)
