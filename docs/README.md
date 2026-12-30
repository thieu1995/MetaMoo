# Getting started with MetaMoo

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaMoo?logo=github&color=24292f)](https://github.com/thieu1995/MetaMoo/releases/latest)
[![PyPI version](https://img.shields.io/pypi/v/metamoo?logo=pypi&logoColor=white)](https://pypi.org/project/metamoo/)
[![Python versions](https://img.shields.io/pypi/pyversions/metamoo?logo=python&logoColor=white)](https://pypi.org/project/metamoo/#files)
[![Downloads](https://static.pepy.tech/badge/metamoo)](https://pepy.tech/project/metamoo)
[![Tests](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml)
[![Release workflow](https://github.com/thieu1995/MetaMoo/actions/workflows/release.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/release.yml)
[![Documentation](https://readthedocs.org/projects/metamoo/badge/?version=latest)](https://metamoo.readthedocs.io/en/latest/)
[![Last release](https://img.shields.io/github/release-date/thieu1995/MetaMoo)](https://github.com/thieu1995/MetaMoo/releases)
[![Contributors](https://img.shields.io/github/contributors/thieu1995/MetaMoo)](https://github.com/thieu1995/MetaMoo/graphs/contributors)
[![Cite MetaMoo](https://img.shields.io/badge/cite-CITATION.cff-0969da)](https://github.com/thieu1995/MetaMoo/blob/main/CITATION.cff)
[![MIT license](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

[🏠 GitHub](https://github.com/thieu1995/MetaMoo) · [🧭 All optimizers](methods/index.md) · [🧩 API reference](api.md) · [💻 Examples](https://github.com/thieu1995/MetaMoo/tree/main/examples) · [📄 Citation](#citing-metamoo) · [📝 ChangeLog](https://github.com/thieu1995/MetaMoo/blob/main/ChangeLog.md) · [📦 PyPI](https://pypi.org/project/metamoo/)

MetaMoo is a Python library for **multi-objective and many-objective optimization**. Its [231 optimizer classes](methods/index.md) include genetic algorithms, differential evolution, particle swarms, decomposition methods and specialized solvers through a common interface.

Use this guide to solve a first problem. If you already have an objective function, go to [choosing an optimizer](choosing.md) or browse the [catalogue](methods/index.md).

## Explore the library

- [Model your decisions](modeling.md) using continuous, integer, binary, categorical or permutation variables.
- [Mix costs and rewards](directions.md) and enforce constraints in your own units.
- [Choose a solver](choosing.md) for many objectives, changing conditions, sparse designs or expensive models.
- [Work with solutions](solutions.md) by plotting a front, setting priorities and replaying the search with a seed.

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

## Citing MetaMoo

Please cite the version of MetaMoo you used and the original papers for your chosen algorithms. Each method page includes its references. Download [CITATION.cff](https://github.com/thieu1995/MetaMoo/blob/main/CITATION.cff) or use the following BibTeX entry.

```bibtex
@software{nguyen2026metamoo,
  author  = {Nguyen, Van Thieu},
  title   = {{MetaMoo}: Multi-objective and many-objective optimization in Python},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/thieu1995/MetaMoo/releases/tag/v1.0.0}
}
```

## Support and development

[Report a problem](https://github.com/thieu1995/MetaMoo/issues) · [Add an optimizer](development.md#add-an-optimizer) · [Testing guide](https://github.com/thieu1995/MetaMoo/blob/main/tests/README.md) · [Release history](https://github.com/thieu1995/MetaMoo/releases) · [MIT license](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

For single-objective optimization, see [MEALPY](https://github.com/thieu1995/mealpy) by [Nguyen Van Thieu](https://github.com/thieu1995).
