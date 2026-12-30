# PESA-II

**Choose occupied objective cells before choosing parents.** `divisions` sets the number of bins per objective. A tournament between two cells favors the less crowded cell. Each step evaluates `pop_size` children even when the surviving front is smaller.

## Example

```python
from metamoo import PESA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = PESA2(epoch=5, pop_size=24, seed=42, divisions=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[D. W. Corne, N. R. Jerram, J. D. Knowles, and M. J. Oates, PESA-II: Region-based selection in evolutionary multiobjective optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2001, 283-290](https://www.researchgate.net/publication/239062948_PESA-II_Region-based_selection_in_evolutionary_multiobjective_optimization).

The paper describes selection on occupied hyperboxes followed by a draw within the chosen box. The MATLAB tournaments and repeated deletion from the fullest boxes implement this idea. We retain its generational update, initial full population and fixed bin count. Flat objectives map to bin zero. MetaMoo also takes constraint violation into account during front extraction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pesa2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pesa2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pesa2.py) · [Catalogue](index.md)
