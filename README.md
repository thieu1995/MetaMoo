# MetaMoo

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaMoo?logo=github&color=24292f)](https://github.com/thieu1995/MetaMoo/releases/latest)
[![Documentation](https://img.shields.io/readthedocs/metamoo?logo=readthedocs&logoColor=white)](https://metamoo.readthedocs.io/en/latest/)
[![CI](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/metamoo?logo=pypi&logoColor=white)](https://pypi.org/project/metamoo/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://github.com/thieu1995/MetaMoo/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-GPLv3-blue?logo=gnu&logoColor=white)](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

**MetaMoo is a Python library for multi-objective and many-objective optimization.** Define your decision variables, objectives and constraints once. Choose a genetic algorithm, a swarm optimizer, a decomposition method or a specialized solver. Use the Pareto front to decide which trade-off fits your application.

[📚 Documentation](https://metamoo.readthedocs.io/en/latest/) · [🧭 Optimizer catalogue](https://metamoo.readthedocs.io/en/latest/methods/) · [💻 Examples](https://github.com/thieu1995/MetaMoo/tree/main/examples) · [📝 ChangeLog](https://github.com/thieu1995/MetaMoo/blob/main/ChangeLog.md) · [📦 PyPI](https://pypi.org/project/metamoo/)

## 📌 What you can do with MetaMoo

- Choose from **231 optimizer classes** with a shared `solve(problem)` interface.
- Model real, integer, binary, categorical and permutation decisions. Combine minimization and maximization in the same problem.
- Solve constrained, sparse, dynamic, multimodal and computationally expensive problems with specialized algorithms.
- Explore the returned solutions, visualize a Pareto front and select a design using your own priorities.

If you use [MEALPY](https://github.com/thieu1995/mealpy), the problem and optimizer classes will look familiar. In MetaMoo, your objective function returns a vector and `model.best_front` gives you a set of candidate decisions.

## 📦 Installation

Python 3.8 or newer is supported. Install from PyPI with

```bash
python -m pip install --upgrade metamoo
```

## 🚀 Solve your first problem

A print shop can adjust the speed of two printers. Running them faster increases output and draws more power. We want to **minimize power** and **maximize output**. The following model uses illustrative coefficients.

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

The solver returns a set of trade-offs. Each member of `model.best_front` has a `solution` containing the decision variables and `objectives` in the original units. With `"max"`, you can read throughput directly in pages per minute.

Each dot below represents a pair of speed settings found by NSGA-II. Moving up increases throughput. Moving left saves power. The orange point is the leftmost solution above the target line.

![NSGA-II trade-offs between printer power and throughput with a 70 pages per minute target](https://raw.githubusercontent.com/thieu1995/MetaMoo/main/docs/printing.png)

Change the target to 50 or 90 and reuse the same front. If the target is a hard requirement throughout the search, pass `constraints=lambda x: 70 - printing(x)[1]` to `Problem`. [Run the annotated example](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_nsga2.py) · [Model constraints](https://metamoo.readthedocs.io/en/latest/directions/)

## 🧭 Choose an optimizer

| Problem or search strategy | Classes to explore | Example |
| --- | --- | --- |
| Pareto ranking and elitism | `NSGA2`, `SPEA2`, `GDE3` | [Integer shipping decisions](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_spea2.py) |
| Many objectives and reference directions | `NSGA3`, `RVEA`, `ThetaDEA`, `AGEMOEA2` | [Service capacity](https://metamoo.readthedocs.io/en/latest/methods/nsga3/) |
| Decomposition into scalar subproblems | `MOEAD`, `MOEADDE`, `MOEADDRA` | [Neighborhood replacement](https://metamoo.readthedocs.io/en/latest/methods/moead/) |
| Swarm search with an archive | `MOPSO`, `SMPSO`, `MOGWO` | [Lighting design](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mopso.py) |
| Feasibility constraints | `CCMO`, `CTAEA`, `PPS`, `URCMO` | [Two cooperating populations](https://metamoo.readthedocs.io/en/latest/methods/ccmo/) |
| Expensive objective evaluations | `ParEGO`, `KRVEA`, `KTA2` | [Surrogate-assisted design](https://metamoo.readthedocs.io/en/latest/methods/krvea/) |
| Large or sparse decisions | `SparseEA`, `MOEAPSL`, `SGECF`, `WOF` | [Sensor activation](https://metamoo.readthedocs.io/en/latest/methods/sgecf/) |
| Preferred regions and knee points | `RNSGA2`, `ISIBEA`, `KnEA` | [Aspiration points](https://metamoo.readthedocs.io/en/latest/methods/rnsga2/) |
| Changing environments | `DNSGA2`, `SGEA` | [Moving objectives](https://metamoo.readthedocs.io/en/latest/methods/dnsga2/) |
| Related tasks and hierarchical decisions | `MOMFEAII`, `NBLEA`, `BLEAQII` | [Leader and follower](https://metamoo.readthedocs.io/en/latest/methods/nblea/) |

Import classes directly and set their algorithm-specific options in the constructor.

```python
from metamoo import MOEAD, NSGA3, SMPSO

genetic = NSGA3(epoch=100, pop_size=70, n_divisions=4, seed=7)
decomposition = MOEAD(epoch=100, pop_size=70, n_neighbors=10, aggregation="pbi", seed=7)
swarm = SMPSO(epoch=100, pop_size=70, mutation_fraction=0.15, seed=7)
```

Pass your `Problem` to the chosen optimizer with `swarm.solve(problem)`, for example. A new call to `solve` starts a fresh run. Set `seed=42` on the optimizer or pass `solve(problem, seed=42)` to reproduce a run with the same inputs, settings and software versions.

See the [selection guide](https://metamoo.readthedocs.io/en/latest/choosing/) for how the methods work and the [catalogue](https://metamoo.readthedocs.io/en/latest/methods/) for parameters, papers and code.

## 🧩 Define your decision variables

| Type | Example bounds | Typical use |
| --- | --- | --- |
| Continuous | `FloatVar([0, 0], [1, 1], name="speeds")` | Equipment settings |
| Integer | `IntegerVar(1, 12, name="workers")` | Staffing |
| Binary | `BinaryVar(n_vars=8, name="projects")` | Select a subset |
| Boolean | `BoolVar(n_vars=4, name="switches")` | Enable features |
| Categorical | `StringVar(valid_sets=(("air", "rail"),), name="mode")` | Transport mode |
| Mixed choices | `MixedSetVar(valid_sets=((1, 2, "auto"),), name="level")` | Configuration options |
| Permutation | `PermutationVar(valid_set=(0, 1, 2, 3), name="order")` | Job sequence |

Use `problem.decode_solution(x)` to recover named values. Match the solver and its operators to your representation. [Learn about mixed variables and batch evaluation](https://metamoo.readthedocs.io/en/latest/modeling/).

### Define a custom problem class

A shipping team can upgrade up to 60 parcels on one route and 40 on another. Express shipping costs more and saves delivery time. The optimizer works with encoded vectors, so decode the parcel counts inside the objective function.

```python
from metamoo import IntegerVar, Problem, SPEA2

class Shipping(Problem):
    def objectives(self, x):
        # Upgrade some parcels on each route to express shipping.
        north, south = self.decode_solution(x)["express"]
        return 2 * north + 3 * south, north + 2 * south

problem = Shipping(
    bounds=IntegerVar([0, 0], [60, 40], name="express"),
    directions=("min", "max"),  # Extra cost, total delivery days saved
)
model = SPEA2(epoch=25, pop_size=50, archive_size=30, seed=42)
model.solve(problem)
for plan in sorted(model.best_front, key=lambda a: a.objectives[0])[:3]:
    print(problem.decode_solution(plan.solution), plan.objectives)
```

### Optimize five objectives and plot a shortlist

```python
import numpy as np
from metamoo import FloatVar, NSGA3, ParallelCoordinatePlot, Problem

# Four services compete for capacity. Minimize average cost and four deficits.
problem = Problem(
    FloatVar([0] * 4, [1] * 4, name="capacity"),
    objectives=lambda x: np.r_[x.mean(), (1 - x)**2],
)
model = NSGA3(epoch=30, pop_size=35, n_divisions=3, seed=7)
model.solve(problem)

# The costs are all in [0, 1]. Shortlist plans with a small worst cost.
plans = sorted(model.best_front, key=lambda a: max(a.objectives))
print("Capacities", plans[0].solution)
print("Cost and deficits", plans[0].objectives)
ParallelCoordinatePlot(save_file_path="services.png", show_plot=False).plot(
    plans[:8], objectives=None
)
```

The first plot axis represents average capacity and the next four represent service deficits. Each line is one plan. For two objectives, call `model.plot_pareto_front(show_plot=True)`. See [working with solutions](https://metamoo.readthedocs.io/en/latest/solutions/) for more plots and decision support.

## 🛠️ Examples and development

The [examples guide](https://github.com/thieu1995/MetaMoo/blob/main/examples/README.md) covers custom problems, genetic operators, feature selection, visualization and decision making. To run the scripts from source, use a virtual environment.

```bash
git clone https://github.com/thieu1995/MetaMoo.git
cd MetaMoo
python -m pip install -e .
python examples/exam_nsga2.py --save printing.png
```

[Contributor guide](https://metamoo.readthedocs.io/en/latest/development/) · [Developer tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/README.md) · [Report an issue](https://github.com/thieu1995/MetaMoo/issues) · [Code of conduct](https://github.com/thieu1995/MetaMoo/blob/main/CODE_OF_CONDUCT.md) · [GPL-3.0 license](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)
