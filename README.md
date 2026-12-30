# MetaMoo

[![CI](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/metamoo?logo=pypi&logoColor=white)](https://pypi.org/project/metamoo/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://github.com/thieu1995/MetaMoo/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

**Find a set of trade-offs for competing objectives in Python.** Define a problem once, then try genetic, decomposition, swarm or surrogate-assisted optimizers with the same `solve` interface. Inspect individual decisions, visualize the front and repeat the search with a fixed seed.

[Algorithm catalogue](docs/methods/index.md) · [Examples](examples/README.md) · [User guide](docs/README.md) · [Benchmark report](docs/results.md) · [ChangeLog](ChangeLog.md)

## 📦 Install

MetaMoo supports Python 3.8 and newer. For the published package, run

```bash
python -m pip install metamoo
```

**This branch targets 0.3.0.dev0.** To try the new classes and run the examples on this page, install the development checkout in a virtual environment.

```bash
git clone --branch dev/0.3.0 https://github.com/thieu1995/MetaMoo.git
cd MetaMoo
python -m pip install -e .
python examples/algorithms/exam_nsga2.py
```

The [catalogue](docs/methods/index.md) links every reviewed method to the original publication, implementation notes, a commented script and its tests. The Python package runs independently of MATLAB.

## 🚀 First run

Suppose one objective favors designs near zero and another favors designs near one. This example minimizes both squared distances and prints three candidate decisions.

```python
from metamoo import FloatVar, NSGA2, Problem

problem = Problem(
    bounds=FloatVar(lb=-2, ub=3),
    objectives=lambda x: (x[0] ** 2, (x[0] - 1) ** 2),
)
model = NSGA2(epoch=40, pop_size=60, seed=42)
fronts = model.solve(problem)

# Order the trade-offs by the first objective for display.
points = sorted(model.best_front, key=lambda a: a.objectives[0])
for point in (points[0], points[len(points) // 2], points[-1]):
    print(point.solution, point.objectives)
print("Designs evaluated", model.nfe_counter)
```

Here the exact Pareto set is the interval [0, 1]. Moving along it improves one objective at the expense of the other. NSGA-II evaluates 60 initial candidates and 40 generations of 60, for **2,460 evaluations**.

| Read this attribute | What it contains |
| --- | --- |
| `fronts[0]` | First nondominated layer of the final population |
| `model.best_front` | The external archive when a method maintains one, otherwise the first layer |
| `point.solution` | Encoded decision vector. Call `problem.decode_solution(point.solution)` for named variables |
| `point.objectives` | Objective values in the units and directions you supplied |
| `point.cv` | Sum of positive constraint residuals. Zero indicates feasibility |
| `model.nfe_counter` | Evaluated candidates, including initialization and any true local probes |

## 🧭 Choose an optimizer

| Your problem | Classes to try | Worked example |
| --- | --- | --- |
| Two or three competing objectives | `NSGA2`, `SPEA2`, `GDE3` | [Differential evolution](docs/methods/gde3.md) |
| Many objectives and reference directions | `NSGA3`, `RVEA`, `AGEMOEA2`, `ThetaDEA` | [Five-objective DTLZ2](docs/methods/nsga3.md) |
| Explicit scalarization or neighborhood search | `MOEAD`, `MOEADDE`, `MOEADDRA` | [PBI and local replacement](docs/methods/moead.md) |
| A swarm with external memory | `GridMOPSO`, `MOPSOCD`, `SMPSO` | [Speed limits and mutation](docs/methods/smpso.md) |
| Feasibility constraints | `NSGA2`, `CTAEA`, `CCMO`, `PPS` | [Two interacting populations](docs/methods/ccmo.md) |
| Expensive, continuous evaluations | `ParEGO`, `KRVEA`, `EIMEGO`, `PBNSGA3` | [Kriging and infill](docs/methods/krvea.md) |
| Many zero decision variables | `SparseEA`, `SparseEA2`, `SNSGA2` | [Joint mask and value mutation](docs/methods/sparseea2.md) |
| A preferred part of the front | `GNSGA2`, `RNSGA2`, `ISIBEA` | [Two aspiration points](docs/methods/rnsga2.md) |
| Selection by indicator contribution | `IBEA`, `HypE`, `SMSEMOA` | [Hypervolume selection](docs/methods/smsemoa.md) |
| Knee points for a shorter decision list | `KnEA` | [Adaptive neighborhoods](docs/methods/knea.md) |
| Uncertain decision variables | `MOEARE`, `NSGA2DTI`, `CNSDEDVC` | [Perturbation sensitivity](docs/methods/cnsdedvc.md) |
| Adaptive reference targets | `ARMOEA`, `RPEA`, `MOMBI2` | [Enhanced IGD](docs/methods/armoea.md) |
| Many variables and few active features | `MSKEA`, `MPMMEA`, `PMMOEA` | [Mining mask patterns](docs/methods/pmmoea.md) |
| Grouped real variables | `WOF`, `LCSA`, `LSMOF` | [Group weights](docs/methods/wof.md) |
| Distinct decisions with similar objectives | `CMMO`, `CoMMEA`, `HREA`, `DNNSGA2` | [Sensor placement](docs/methods/commea.md) |
| Changing objectives or constraints | `DNSGA2`, `SGEA` | [A moving target](docs/methods/dnsga2.md) |
| Feature count versus prediction error | `DAEA` | [Binary feature selection](docs/methods/daea.md) |
| Previously evaluated designs | `SMOA`, `ISMOA` | [Fill gaps one design at a time](docs/methods/ismoa.md) |
| Multiple related tasks | `MOMFEA`, `MOMFEAII` | [Learn when to share information](docs/methods/momfeaii.md) |
| Many real variables | `DGEA`, `FLEA`, `FDV` | [Adjust decision precision](docs/methods/fdv.md) |
| Expensive constraints | `RGAM12`, `RGAM22` | [Model violation separately](docs/methods/rgam12.md) |
| Smooth objectives | `FRCGM`, `MOSD`, `Izui` | [Find a common descent direction](docs/methods/mosd.md) |

See the [NSGA-II family guide](docs/README.md#similar-names-in-the-nsga-ii-family) for the differences between dynamic population growth, environmental change detection and decision-space niching.

### Swap classes on the same problem

```python
from metamoo import MOEAD, NSGA3, RVEA, SMPSO
from metamoo.core.benchmark import get_dtlz2_problem

problem = get_dtlz2_problem(n_objs=5)
solvers = [
    NSGA3(epoch=10, pop_size=35, n_divisions=3, seed=7),
    MOEAD(epoch=10, pop_size=35, n_neighbors=7, aggregation="pbi", seed=7),
    RVEA(epoch=10, pop_size=35, alpha=2, fr=0.2, seed=7),
    SMPSO(epoch=10, pop_size=35, mutation_fraction=0.15, seed=7),
]
for solver in solvers:
    solver.solve(problem)
    print(type(solver).__name__, len(solver.best_front), solver.nfe_counter)
```

These short runs demonstrate the API. Front size alone cannot tell you which solver converged better. For a benchmark, match evaluation budgets, use the same reference data and run multiple seeds.

### Set a limit on expensive evaluations

Suppose a simulation takes several minutes. Use a surrogate to explore many candidates between calls. Here the initial design costs 30 evaluations, followed by at most three new designs in each of four rounds.

```python
from metamoo import EDNARMOEA
from metamoo.core.benchmark import get_zdt1_problem

# Stand in for a costly real-valued problem with two objectives.
problem = get_zdt1_problem()
solver = EDNARMOEA(
    epoch=4, pop_size=24, initial=30, batch=3, seed=42,
    inner=3, steps=12, draws=10,  # Small network training and prediction budgets for this demo.
)
solver.solve(problem)
assert solver.nfe_counter <= 42
print("Real evaluations", solver.nfe_counter)
print("One evaluated trade-off", solver.best_front[0].objectives)
```

`pop_size` controls the number of candidates in each surrogate generation. Increase `inner` to search the surrogate for longer or `draws` to estimate predictive uncertainty with more samples. Both changes cost compute time without increasing the upper bound on real evaluations. See [EDN-ARMOEA](docs/methods/ednarmoea.md) for the model assumptions.

### Minimize cost and maximize yield under constraints

```python
from metamoo import CCMO, FloatVar, Problem

problem = Problem(
    bounds=FloatVar(lb=[0, 0], ub=[1, 1]),
    objectives=lambda x: (x.sum(), x.prod()),
    directions=("min", "max"),
    # Each residual must be <= 0. Limit total material and require x[0] >= 0.2.
    constraints=lambda x: (x.sum() - 1.2, 0.2 - x[0]),
)
solver = CCMO(epoch=12, pop_size=30, variation="ga", seed=42)
solver.solve(problem)
feasible = [a for a in solver.best_front if a.cv == 0]
if feasible:
    preferred = max(feasible, key=lambda a: a.objectives[1])
    print("Highest feasible yield found", preferred.objectives[1])
    print("Design", preferred.solution)
```

All objectives default to minimization. Use `directions` to keep rewards positive in results and plots. Return a vector of signed residuals from `constraints` or one row per candidate from `constraints_batch`. Check the method page for constraint support.

### Add one expensive observation per round

```python
from metamoo import ParEGO
from metamoo.core.benchmark import get_zdt1_problem

# 16 initial observations plus one true observation per epoch.
solver = ParEGO(epoch=4, pop_size=20, initial=16, inner=8, seed=0)
solver.solve(get_zdt1_problem())
assert solver.nfe_counter == 20
print("Observed trade-offs", len(solver.best_front))
```

Here `inner` controls the genetic search on the model. Each predicted candidate costs no additional call to the real objective. For a vectorized objective see the [batch evaluation example](examples/exam_batch.py).

### Solve two related tasks in one run

Use a separate `Problem` for each task. They can have different numbers of variables and different bounds. The solver shares information through normalized decision coordinates, so put corresponding variables in the same order.

```python
from metamoo import FloatVar, MOMFEAII, Problem

main = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x.sum(), (1 - x) @ (1 - x)))
extra = Problem(FloatVar([0] * 3, [1] * 3), objectives=lambda x: (x.sum(), abs(2 - x.sum())))
# The two tasks share 24 individuals. Every trial is evaluated on just one task.
solver = MOMFEAII(epoch=6, pop_size=24, tasks=[extra], seed=42)
solver.solve(main)
assert solver.nfe_counter == 24 * 7
for task, front in zip(("main", "extra"), solver.task_fronts):
    print(task, "first trade-off", front[0].objectives)
print("Last transfer probability", solver.transfer[0, 1])
```

Use [MOMFEA](docs/methods/momfea.md) with `rmp=0.3` for a fixed transfer probability. To handle several constraints on one problem, see [MTCMO](docs/methods/mtcmo.md). It builds its own auxiliary task.

## 📈 Plot the front and inspect progress

```python
from metamoo import NSGA2
from metamoo.core.benchmark import get_zdt1_problem

solver = NSGA2(epoch=30, pop_size=50, seed=42, save_history=True)
solver.solve(get_zdt1_problem())
solver.plot_pareto_front(show_plot=False, save_file_path="front.png")
solver.plot_convergence(show_plot=False, save_file_path="igd.png")
```

![NSGA-II approaches the analytical ZDT1 front at four recorded epochs](https://raw.githubusercontent.com/thieu1995/MetaMoo/main/docs/zdt1.png)

`save_history=True` stores one objective matrix per epoch. The IGD curve needs a reference front. ZDT1 provides one. For your own problem pass `reference=...` to `plot_convergence`. See [plotting examples](examples/visualizer) for scatter plots, parallel coordinates and more.

## 🔁 Reproduce a run

`solve(problem, seed=0)` overrides the constructor seed for one run. A new solve resets search state and history. Use deterministic objectives and record the data, seed, custom operator settings, Python version and dependencies. The [user guide](docs/README.md) explains operator seed overrides and how to decode mixed variables.

## 📊 Published benchmarks

The [0.2.0 comparison with pymoo](docs/results.md) reports HV, IGD, runtime and paired tests for 30 seeds on ZDT1–6, DTLZ1–7 and additional many-objective DTLZ cases. The new 0.3.0 methods are outside that report. [Replay the measurements](benchmarks) or explore [changes since 0.1.0](docs/variants.md).

## 🛠️ Development

```bash
python -m pip install -e ".[test]" ruff -r docs/requirements.txt
python -m pytest -q
ruff check metamoo examples tests benchmarks
mkdocs build --strict
```

Read the [contributor guide](docs/development.md) before adding an optimizer. [Report an issue](https://github.com/thieu1995/MetaMoo/issues) · [Code of conduct](CODE_OF_CONDUCT.md) · [GPL-3.0 license](LICENSE)
