# Getting started with MetaMoo

MetaMoo is a Python library for **multi-objective and many-objective optimization**. It offers genetic algorithms, differential evolution, particle swarms, decomposition methods and specialized solvers through a common interface.

Use this guide to solve a first problem. If you already have an objective function, go to [choosing an optimizer](choosing.md) or browse the [catalogue](methods/index.md).

## Installation

Use a virtual environment with Python 3.8 or newer.

```bash
python -m pip install --upgrade metamoo
```

## From decisions to a Pareto front

A print shop operates two printers. The decision is a pair of speeds between zero and full speed. The shop wants to minimize the power draw and maximize the number of pages printed each minute. The coefficients below are illustrative.

A faster setting can cost more power, so we ask NSGA-II for a set of alternatives. A solution is **nondominated** if no other solution under consideration is at least as good in both objectives and strictly better in one.

```python
from metamoo import FloatVar, NSGA2, Problem

def printing(x):
    # The two decisions are speed fractions. The outputs are kW and pages/min.
    a, b = x
    return 1.5 * a**2 + 0.6 * b**2, 60 * a + 40 * b

problem = Problem(
    bounds=FloatVar([0, 0], [1, 1], name="speeds"),
    objectives=printing,
    directions=("min", "max"),
)
model = NSGA2(epoch=40, pop_size=60, seed=42)
model.solve(problem)

# Choose the lowest-power solution that meets the throughput target.
options = [a for a in model.best_front if a.objectives[1] >= 70]
if options:
    plan = min(options, key=lambda a: a.objectives[0])
    print("Speed settings", problem.decode_solution(plan.solution))
    print("Power and output", plan.objectives)
else:
    print("No plan found at 70 pages/min. Inspect the available speeds.")
```

![The two-printer front with a 70 pages per minute target](printing.png)

The dashed line represents the shop's preferred minimum throughput. The highlighted solution meets that target with the least power among the returned choices. Changing this preference takes only another pass over the front. To enforce a requirement during the search, use a [constraint](directions.md#hard-constraints).

Download the [complete example](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_nsga2.py) and run `python examples/exam_nsga2.py --save printing.png` from a checkout to generate the figure.

## Continue with your own application

| I want to… | Start here |
| --- | --- |
| Pick a search method for my problem | [Optimizer families and selection guide](choosing.md) |
| Look up a class, constructor or paper | [Algorithm catalogue](methods/index.md) |
| Model integer, binary or mixed decisions | [Decision variables and custom classes](modeling.md) |
| Maximize a benefit and satisfy limits | [Directions and constraints](directions.md) |
| Select a solution, plot history or repeat a run | [Working with Pareto fronts](solutions.md) |
| Customize the solver or write an algorithm | [API reference](api.md) and [development](development.md) |

The [examples directory](https://github.com/thieu1995/MetaMoo/blob/main/examples/README.md) includes applications, operator choices, decision support and visualizations. All examples use the public Python API.
