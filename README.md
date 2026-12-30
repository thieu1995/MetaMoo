# MetaMoo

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

**MetaMoo is a Python library for multi-objective and many-objective optimization.** Define your decision variables, objectives and constraints once. Choose a genetic algorithm, a swarm optimizer, a decomposition method or a specialized solver. Use the Pareto front to decide which trade-off fits your application.

[🧭 All optimizers](#optimizer-catalogue) · [📚 User guide](https://metamoo.readthedocs.io/en/latest/) · [💻 Examples](https://github.com/thieu1995/MetaMoo/tree/main/examples) · [📈 Visualization](https://metamoo.readthedocs.io/en/latest/solutions/) · [📄 Citation](#citing-metamoo) · [📝 ChangeLog](https://github.com/thieu1995/MetaMoo/blob/main/ChangeLog.md) · [📦 PyPI](https://pypi.org/project/metamoo/)

## 📌 What you can do with MetaMoo

- Choose from [**231 optimizer classes**](#optimizer-catalogue) with a shared `solve(problem)` interface.
- Model real, integer, binary, categorical and permutation decisions. Combine minimization and maximization in the same problem.
- Solve constrained, sparse, dynamic, multimodal and computationally expensive problems with specialized algorithms.
- Explore the returned solutions, visualize a Pareto front and select a design using your own priorities.

If you use [MEALPY](https://github.com/thieu1995/mealpy), the problem and optimizer classes will look familiar. In MetaMoo, your objective function returns a vector and `model.best_front` gives you a set of candidate decisions.

## 📦 Installation

MetaMoo supports **Python 3.8 and later**. The core dependencies are NumPy, SciPy, Matplotlib, pandas and seaborn. Install the [latest release](https://github.com/thieu1995/MetaMoo/releases/latest) from PyPI with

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

## 🛠️ Examples and development

The [examples guide](https://github.com/thieu1995/MetaMoo/blob/main/examples/README.md) covers custom problems, genetic operators, feature selection, visualization and decision making. To run the scripts from source, use a virtual environment.

```bash
git clone https://github.com/thieu1995/MetaMoo.git
cd MetaMoo
python -m pip install -e .
python examples/exam_nsga2.py --save printing.png
```

[Contributor guide](https://metamoo.readthedocs.io/en/latest/development/) · [Developer tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/README.md) · [Report an issue](https://github.com/thieu1995/MetaMoo/issues) · [Code of conduct](https://github.com/thieu1995/MetaMoo/blob/main/CODE_OF_CONDUCT.md) · [MIT license](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

## Optimizer catalogue

Find an algorithm by its published name, Python class or search mechanism with **Ctrl+F** or **⌘F**. Follow an algorithm link for the paper, parameters or a runnable example. Import the class in the middle column directly, for example `from metamoo import NSGA2, MOEAD, RVEA`.

There are **231 distinct optimizers** and **232 import names**. `DPPPS` is a compatibility alias for `TriP`. See [choosing an optimizer](https://metamoo.readthedocs.io/en/latest/choosing/) for a guide by problem type.

<!-- optimizer-table:start -->

| Algorithm | Python class | Search mechanism |
| --- | --- | --- |
| [A-NSGA-III](https://metamoo.readthedocs.io/en/latest/methods/ansga3/) | `ANSGA3` | Adaptive simplex directions for crowded NSGA-III niches |
| [AB-SAEA](https://metamoo.readthedocs.io/en/latest/methods/absaea/) | `ABSAEA` | Switch from angle-only selection to angle-penalized surrogate infill |
| [AdaW](https://metamoo.readthedocs.io/en/latest/methods/adaw/) | `AdaW` | Generate weights from archive points in uncovered niches |
| [ADSAPSO](https://metamoo.readthedocs.io/en/latest/methods/adsapso/) | `ADSAPSO` | Select informative variables and run a surrogate swarm in the reduced space |
| [AGE-II](https://metamoo.readthedocs.io/en/latest/methods/ageii/) | `AGEII` | Minimize the worst additive approximation errors to an epsilon archive |
| [AGE-MOEA](https://metamoo.readthedocs.io/en/latest/methods/agemoea/) | `AGEMOEA` | Estimate the front exponent from the point nearest the diagonal |
| [AGE-MOEA-II](https://metamoo.readthedocs.io/en/latest/methods/age2/) | `AGEMOEA2` | Estimate curvature by Newton iteration and approximate geodesic distances |
| [AR-MOEA](https://metamoo.readthedocs.io/en/latest/methods/armoea/) | `ARMOEA` | Adapt reference rays with an archive and enhanced inverted generational distance |
| [Balanced NSGA-II](https://metamoo.readthedocs.io/en/latest/variants/) | `BalancedNSGA2` | Spread tied slots over distinct objective vectors |
| [BCE-IBEA](https://metamoo.readthedocs.io/en/latest/methods/bce_ibea/) | `BCEIBEA` | Pareto niche exploration coupled to epsilon-IBEA |
| [BCE-MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/bce_moead/) | `BCEMOEAD` | Adaptive exploration of sparse Pareto niches alongside decomposition |
| [BiCo](https://metamoo.readthedocs.io/en/latest/methods/bico/) | `BiCo` | Approach constraint boundaries from both feasible and infeasible sides |
| [BiGE](https://metamoo.readthedocs.io/en/latest/methods/bige/) | `BiGE` | Balance proximity and crowding with a second two-goal Pareto sort |
| [BLEAQ-II](https://metamoo.readthedocs.io/en/latest/methods/bleaqii/) | `BLEAQII` | Approximate both the optimal response and the lower optimal value |
| [c-DPEA](https://metamoo.readthedocs.io/en/latest/methods/cdpea/) | `CDPEA` | Couple strict and regionally penalized populations for constrained problems |
| [C-MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/cmoead/) | `CMOEAD` | Feasibility-first decomposition with PBI for feasible pairs |
| [C-TAEA](https://metamoo.readthedocs.io/en/latest/methods/ctaea/) | `CTAEA` | Coordinate convergence and diversity archives for constrained search |
| [C-TSEA](https://metamoo.readthedocs.io/en/latest/methods/ctsea/) | `CTSEA` | Two-stage constrained search with adaptive references |
| [C3M](https://metamoo.readthedocs.io/en/latest/methods/c3m/) | `C3M` | Process individual constraints in order of difficulty |
| [CA-MOEA](https://metamoo.readthedocs.io/en/latest/methods/camoea/) | `CAMOEA` | Fit reference points to irregular fronts with Ward clustering |
| [CAEAD](https://metamoo.readthedocs.io/en/latest/methods/caead/) | `CAEAD` | Alternate relaxation and tightening in a constrained helper population |
| [CCGDE3](https://metamoo.readthedocs.io/en/latest/methods/ccgde3/) | `CCGDE3` | Cooperate across two randomly partitioned variable groups using GDE3 |
| [CCMO](https://metamoo.readthedocs.io/en/latest/methods/ccmo/) | `CCMO` | Coevolve constrained and unconstrained populations with shared offspring |
| [CLIA](https://metamoo.readthedocs.io/en/latest/methods/clia/) | `CLIA` | Cascade clustering with incremental reference learning |
| [CMEGL](https://metamoo.readthedocs.io/en/latest/methods/cmegl/) | `CMEGL` | Use a global helper and a variable-size local auxiliary population |
| [CMME](https://metamoo.readthedocs.io/en/latest/methods/cmme/) | `CMME` | Combine constraint-aware strength, regional density and theta dominance |
| [CMMO](https://metamoo.readthedocs.io/en/latest/methods/cmmo/) | `CMMO` | Share offspring between joint-space and decision-space populations |
| [CMOCSO](https://metamoo.readthedocs.io/en/latest/methods/cmocso/) | `CMOCSO` | Share offspring between a constrained competitive swarm and a cooperative genetic population |
| [CMOEA-MS](https://metamoo.readthedocs.io/en/latest/methods/cmoea_ms/) | `CMOEA_MS` | Switch between joint density–violation ranking and constraint priority |
| [CMOEMT](https://metamoo.readthedocs.io/en/latest/methods/cmoemt/) | `CMOEMT` | Transfer designs between three tasks with different constraint handling |
| [CMOPSO](https://metamoo.readthedocs.io/en/latest/methods/cmopso/) | `CMOPSO` | Choose a guide for each particle by angular competition between elites |
| [CMOQLMT](https://metamoo.readthedocs.io/en/latest/methods/cmoqlmt/) | `CMOQLMT` | Choose an auxiliary constrained search by Q-learning |
| [CMOSMA](https://metamoo.readthedocs.io/en/latest/methods/cmosma/) | `CMOSMA` | Train separate decision maps for constrained and unconstrained populations |
| [CNSDE-DVC](https://metamoo.readthedocs.io/en/latest/methods/cnsdedvc/) | `CNSDEDVC` | Classify variables by perturbation sensitivity and alternate two differential searches |
| [CoMMEA](https://metamoo.readthedocs.io/en/latest/methods/commea/) | `CoMMEA` | Search for global and local Pareto sets with two cooperating populations |
| [CPS-MOEA](https://metamoo.readthedocs.io/en/latest/methods/cpsmoea/) | `CPSMOEA` | Preselect differential trials using nearest-neighbour classification |
| [CSEA](https://metamoo.readthedocs.io/en/latest/methods/csea/) | `CSEA` | Classification-assisted selection with radar-grid references |
| [DAEA](https://metamoo.readthedocs.io/en/latest/methods/daea/) | `DAEA` | Select binary feature subsets while limiting duplicate objective pairs |
| [DCNSGA-III](https://metamoo.readthedocs.io/en/latest/methods/dcnsga3/) | `DCNSGA3` | Tighten a separate dynamic boundary for each constraint |
| [DEA-GNG](https://metamoo.readthedocs.io/en/latest/methods/deagng/) | `DEAGNG` | Learn reference directions and local scalarization penalties with growing neural gas |
| [DGEA](https://metamoo.readthedocs.io/en/latest/methods/dgea/) | `DGEA` | Generate offspring by adaptive directional sampling |
| [DMOEA-eC](https://metamoo.readthedocs.io/en/latest/methods/dmoeaec/) | `DMOEAeC` | Rotate the primary objective and treat the remaining costs as epsilon constraints |
| [dMOPSO](https://metamoo.readthedocs.io/en/latest/methods/dmopso/) | `DMOPSO` | Decompose by PBI and restart stagnant particles using Gaussian samples |
| [DN-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/dnnsga2/) | `DNNSGA2` | Compete against nearby decisions and preserve separated designs during survival |
| [DNSGA-II](https://metamoo.readthedocs.io/en/latest/methods/dnsga2/) | `DNSGA2` | Detect environmental changes and restart a fraction of NSGA-II |
| [DP-PPS](https://metamoo.readthedocs.io/en/latest/methods/dppps/) | `DPPPS` | Compatibility name for TriP |
| [DSPCMDE](https://metamoo.readthedocs.io/en/latest/methods/dspcmde/) | `DSPCMDE` | Blend constrained and unconstrained ranks on a cosine schedule |
| [DWU](https://metamoo.readthedocs.io/en/latest/methods/dwu/) | `DWU` | Spread solutions in decision space using dominance weights |
| [Dynamic NSGA-II](https://metamoo.readthedocs.io/en/latest/choosing/#similar-names-in-the-nsga-ii-family) | `DynamicNSGA2` | Grow the population in stages |
| [e-MOEA](https://metamoo.readthedocs.io/en/latest/methods/epsilonmoea/) | `EpsilonMOEA` | Evolve a steady-state population alongside an epsilon-box archive |
| [EAG-MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/eag_moead/) | `EAGMOEAD` | Credit subproblems whose offspring enter an external population |
| [EDN-ARMOEA](https://metamoo.readthedocs.io/en/latest/methods/ednarmoea/) | `EDNARMOEA` | Select expensive evaluations using dropout uncertainty and adaptive reference coverage |
| [EFR-RR](https://metamoo.readthedocs.io/en/latest/methods/efrrr/) | `EFRRR` | Restrict ensemble fitness ranking to the closest reference directions |
| [EIM-EGO](https://metamoo.readthedocs.io/en/latest/methods/eimego/) | `EIMEGO` | Evaluate the expected improvement matrix against every current Pareto point |
| [EMCMO](https://metamoo.readthedocs.io/en/latest/methods/emcmo/) | `EMCMO` | Transfer parents or offspring according to cross-task survival |
| [EMMOEA](https://metamoo.readthedocs.io/en/latest/methods/emmoea/) | `EMMOEA` | Select expensive evaluations by expected indicator improvement |
| [EMyO-C](https://metamoo.readthedocs.io/en/latest/methods/emyoc/) | `EMyOC` | Cluster normalized objective directions and keep the nearest design to the ideal per cluster |
| [ENS-MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/ens_moead/) | `ENSMOEAD` | Learn a distribution over MOEA/D neighborhood sizes |
| [ESBCEO](https://metamoo.readthedocs.io/en/latest/methods/esbceo/) | `ESBCEO` | Entropy-guided Bayesian coevolution |
| [FDV](https://metamoo.readthedocs.io/en/latest/methods/fdv/) | `FDV` | Refine a fuzzy grid before switching to full precision |
| [FLEA](https://metamoo.readthedocs.io/en/latest/methods/flea/) | `FLEA` | Sample large decision spaces along reference directions |
| [FRCG-M](https://metamoo.readthedocs.io/en/latest/methods/frcgm/) | `FRCGM` | Run Fletcher–Reeves conjugate gradients on parallel weighted sums |
| [g-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/gnsga2/) | `GNSGA2` | Prioritize solutions Pareto-comparable to an aspiration point |
| [GDE3](https://metamoo.readthedocs.io/en/latest/methods/gde3/) | `GDE3` | Pairwise weak dominance with iterative crowding truncation |
| [GFM-MOEA](https://metamoo.readthedocs.io/en/latest/methods/gfmmoea/) | `GFMMOEA` | Guide selection by a fitted power surface |
| [GLMO](https://metamoo.readthedocs.io/en/latest/methods/glmo/) | `GLMO` | Grouped and linked polynomial mutation |
| [GPSO-M](https://metamoo.readthedocs.io/en/latest/methods/gpsom/) | `GPSOM` | Refine weighted sub-swarm guides with bounded gradient steps |
| [GrEA](https://metamoo.readthedocs.io/en/latest/methods/grea/) | `GrEA` | Use grid dominance, neighborhood crowding and cell position for selection |
| [HEA](https://metamoo.readthedocs.io/en/latest/methods/hea/) | `HEA` | Hyper-dominance degree with direction coverage |
| [HeE-MOEA](https://metamoo.readthedocs.io/en/latest/methods/heemoea/) | `HeEMOEA` | Heterogeneous ensemble lower confidence bounds |
| [HHC-MMEA](https://metamoo.readthedocs.io/en/latest/methods/hhcmmea/) | `HHCMMEA` | Hybrid hierarchical clustering for sparse multimodal fronts |
| [hpaEA](https://metamoo.readthedocs.io/en/latest/methods/hpaea/) | `HpaEA` | Identify promising points using local hyperplanes |
| [HREA](https://metamoo.readthedocs.io/en/latest/methods/hrea/) | `HREA` | Preserve separated local Pareto fronts according to a hierarchy of trade-offs |
| [HypE](https://metamoo.readthedocs.io/en/latest/methods/hype/) | `HypE` | Estimate shared hypervolume for mating and iterative front deletion |
| [I-DBEA](https://metamoo.readthedocs.io/en/latest/methods/idbea/) | `IDBEA` | Replace one direction at a time using intercepts and adaptive feasibility tolerance |
| [I-SIBEA](https://metamoo.readthedocs.io/en/latest/methods/isibea/) | `ISIBEA` | Steer hypervolume selection with accepted and rejected trade-offs |
| [I-SMOA](https://metamoo.readthedocs.io/en/latest/methods/ismoa/) | `ISMOA` | Iteratively refine a supervised front one sample at a time |
| [IBEA](https://metamoo.readthedocs.io/en/latest/methods/ibea/) | `IBEA` | Adaptive additive-epsilon indicator selection |
| [ICMA](https://metamoo.readthedocs.io/en/latest/methods/icma/) | `ICMA` | Use a constraint-aware ratio indicator and a second mating archive |
| [IM-MOEA](https://metamoo.readthedocs.io/en/latest/methods/immoea/) | `IMMOEA` | Learn inverse Gaussian processes within angular regions |
| [IM-MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/immoead/) | `IMMOEAD` | Route inverse-model trials to their best decomposition neighbourhood |
| [IMTCMO](https://metamoo.readthedocs.io/en/latest/methods/imtcmo/) | `IMTCMO` | Mix angular neighbours and elite differential trials in two tasks |
| [Interactive MOPSO](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_imopso.py) | `IMOPSO` | Select swarm leaders interactively or with a callback |
| [Izui](https://metamoo.readthedocs.io/en/latest/methods/izui/) | `Izui` | Infer scalarization weights by linear programming and take bounded gradient steps |
| [K-RVEA](https://metamoo.readthedocs.io/en/latest/methods/krvea/) | `KRVEA` | Use Kriging uncertainty and reference-vector coverage to select expensive evaluations |
| [KnEA](https://metamoo.readthedocs.io/en/latest/methods/knea/) | `KnEA` | Prefer knees of each nondominated front within adaptive neighborhoods |
| [KTA2](https://metamoo.readthedocs.io/en/latest/methods/kta2/) | `KTA2` | Kriging-assisted two-archive search |
| [KTS](https://metamoo.readthedocs.io/en/latest/methods/kts/) | `KTS` | Kriging search balancing objective quality and feasibility |
| [LCSA](https://metamoo.readthedocs.io/en/latest/methods/lcsa/) | `LCSA` | Alternate decision-space evolution with a search over linear combinations of the population |
| [LERD](https://metamoo.readthedocs.io/en/latest/methods/lerd/) | `LERD` | Evolve binary variable partitions as a second optimization problem |
| [LMEA](https://metamoo.readthedocs.io/en/latest/methods/lmea/) | `LMEA` | Cluster decision variables by their effect on objective vectors |
| [LMOCSO](https://metamoo.readthedocs.io/en/latest/methods/lmocso/) | `LMOCSO` | Accelerate losing particles using the change in velocity |
| [LMOEA-DS](https://metamoo.readthedocs.io/en/latest/methods/lmoeads/) | `LMOEADS` | Sample guides from both bounds before two rounds of reproduction |
| [LMPFE](https://metamoo.readthedocs.io/en/latest/methods/lmpfe/) | `LMPFE` | Fit separate power surfaces to different parts of the evolving Pareto front |
| [LSMOF](https://metamoo.readthedocs.io/en/latest/methods/lsmof/) | `LSMOF` | Optimize distances along paired decision rays using set hypervolume |
| [M-PAES](https://metamoo.readthedocs.io/en/latest/methods/mpaes/) | `MPAES` | Combine local Pareto archived evolution strategies with repeated recombination |
| [MaOEA-CSS](https://metamoo.readthedocs.io/en/latest/methods/maoeacss/) | `MaOEACSS` | Coordinate angular diversity and scalar convergence in both selection stages |
| [MaOEA-DDFC](https://metamoo.readthedocs.io/en/latest/methods/maoeaddfc/) | `MaOEADDFC` | Combine directional diversity with favorable convergence |
| [MaOEA-IGD](https://metamoo.readthedocs.io/en/latest/methods/maoeaigd/) | `MaOEAIGD` | Estimate extreme points and assign survivors to an IGD reference plane |
| [MaOEA-IT](https://metamoo.readthedocs.io/en/latest/methods/maoeait/) | `MaOEAIT` | Learn a decision subspace before optimizing reference lines independently |
| [MaOEA-R&D](https://metamoo.readthedocs.io/en/latest/methods/maoeard/) | `MaOEARD` | Find target points in balanced groups and spread solutions inside their objective bounds |
| [MCCMO](https://metamoo.readthedocs.io/en/latest/methods/mccmo/) | `MCCMO` | Merge cooperating constraint populations as their searches stabilize |
| [MCEA-D](https://metamoo.readthedocs.io/en/latest/methods/mcead/) | `MCEAD` | Classifier-assisted decomposition with one margin model per direction |
| [MGSAEA](https://metamoo.readthedocs.io/en/latest/methods/mgsaea/) | `MGSAEA` | Multigranularity surrogates for expensive constraints |
| [MMEA-WI](https://metamoo.readthedocs.io/en/latest/methods/mmeawi/) | `MMEAWI` | Weight the additive epsilon indicator by decision-space proximity |
| [MMOPSO](https://metamoo.readthedocs.io/en/latest/methods/mmopso/) | `MMOPSO` | Alternate decomposition guides and random archive guides with genetic search |
| [MO-CMA](https://metamoo.readthedocs.io/en/latest/methods/mocma/) | `MOCMA` | Adapt one Gaussian mutation distribution per survivor |
| [MO-EGS](https://metamoo.readthedocs.io/en/latest/methods/moegs/) | `MOEGS` | Estimate descent directions from Gaussian probes and adapt the exploration scale |
| [MO-L2SMEA](https://metamoo.readthedocs.io/en/latest/methods/mol2smea/) | `MOL2SMEA` | Linear subspace surrogate search with evolving Gaussian directions |
| [MO-MFEA](https://metamoo.readthedocs.io/en/latest/methods/momfea/) | `MOMFEA` | Share a normalized decision space across multiple optimization tasks |
| [MO-MFEA-II](https://metamoo.readthedocs.io/en/latest/methods/momfeaii/) | `MOMFEAII` | Learn a symmetric matrix of task transfer probabilities |
| [MO_Ring_PSO_SCD](https://metamoo.readthedocs.io/en/latest/methods/ringpsoscd/) | `RingPSOSCD` | Maintain personal and ring archives using crowding in two spaces |
| [MOCell](https://metamoo.readthedocs.io/en/latest/methods/mocell/) | `MOCell` | Mate inside toroidal neighborhoods and feed archive solutions back to cells |
| [MOCGDE](https://metamoo.readthedocs.io/en/latest/methods/mocgde/) | `MOCGDE` | Combine conjugate gradients on aligned variables with differential trials on conflicting ones |
| [MOEA-DD](https://metamoo.readthedocs.io/en/latest/methods/moeadd/) | `MOEADD` | Balance dominance ranks with decomposition and isolated regions |
| [MOEA-DVA](https://metamoo.readthedocs.io/en/latest/methods/moeadva/) | `MOEADVA` | Separate diversity variables from interacting convergence groups |
| [MOEA-IGD-NS](https://metamoo.readthedocs.io/en/latest/methods/moeaigdns/) | `MOEAIGDNS` | Truncate the splitting front by enhanced IGD against a diverse archive |
| [MOEA-PC](https://metamoo.readthedocs.io/en/latest/methods/moeapc/) | `MOEAPC` | Assign steady-state differential evolution trials to polar grid cells |
| [MOEA-PSL](https://metamoo.readthedocs.io/en/latest/methods/moeapsl/) | `MOEAPSL` | Learning sparse Pareto sets in latent spaces |
| [MOEA-RE](https://metamoo.readthedocs.io/en/latest/methods/moeare/) | `MOEARE` | Reevaluate perturbed decisions and select robust archive representatives |
| [MOEA/D](https://metamoo.readthedocs.io/en/latest/methods/moead/) | `MOEAD` | Multi-objective evolutionary algorithm based on decomposition with five scalarization choices |
| [MOEA/D-AWA](https://metamoo.readthedocs.io/en/latest/methods/moead_awa/) | `MOEADAWA` | Move Chebyshev weights toward sparse parts of the external front |
| [MOEA/D-CMA](https://metamoo.readthedocs.io/en/latest/methods/moeadcma/) | `MOEADCMA` | Use covariance adaptation for selected decomposition subproblems |
| [MOEA/D-DAE](https://metamoo.readthedocs.io/en/latest/methods/moead_dae/) | `MOEADDAE` | Detect constrained stagnation and temporarily relax penalties |
| [MOEA/D-DCWV](https://metamoo.readthedocs.io/en/latest/methods/moead_dcwv/) | `MOEADDCWV` | Control the weight distribution with an intermediate objective value |
| [MOEA/D-DE](https://metamoo.readthedocs.io/en/latest/methods/moead_de/) | `MOEADDE` | Differential trials with local or global bounded replacement |
| [MOEA/D-DQN](https://metamoo.readthedocs.io/en/latest/methods/moead_dqn/) | `MOEADDQN` | Learn operator values with experience replay and a target network |
| [MOEA/D-DRA](https://metamoo.readthedocs.io/en/latest/methods/moead_dra/) | `MOEADDRA` | Dynamic resource allocation by relative scalar improvement |
| [MOEA/D-DU](https://metamoo.readthedocs.io/en/latest/methods/moead_du/) | `MOEADDU` | Distance-based replacement of a single neighboring subproblem |
| [MOEA/D-DYTS](https://metamoo.readthedocs.io/en/latest/methods/moead_dyts/) | `MOEADDYTS` | Choose reproduction operators with dynamic Thompson sampling |
| [MOEA/D-EGO](https://metamoo.readthedocs.io/en/latest/methods/moeadego/) | `MOEADEGO` | Optimize expected improvement for many subproblems with local Gaussian processes |
| [MOEA/D-FRRMAB](https://metamoo.readthedocs.io/en/latest/methods/moead_frrmab/) | `MOEADFRRMAB` | Select four differential operators by recent fitness-rate rank |
| [MOEA/D-M2M](https://metamoo.readthedocs.io/en/latest/methods/moead_m2m/) | `MOEADM2M` | Solve angular subregions as cooperating multiobjective problems |
| [MOEA/D-MRDL](https://metamoo.readthedocs.io/en/latest/methods/moead_mrdl/) | `MOEADMRDL` | Gate neighborhood replacements by maximum relative diversity loss |
| [MOEA/D-PaS](https://metamoo.readthedocs.io/en/latest/methods/moead_pas/) | `MOEADPaS` | Choose an Lp scalarization separately for each direction |
| [MOEA/D-PFE](https://metamoo.readthedocs.io/en/latest/methods/moead_pfe/) | `MOEADPFE` | Estimate radial front shape and filter directions by an alpha shape |
| [MOEA/D-STM](https://metamoo.readthedocs.io/en/latest/methods/moead_stm/) | `MOEADSTM` | Match subproblems and candidate solutions using two preference orders |
| [MOEA/D-UR](https://metamoo.readthedocs.io/en/latest/methods/moead_ur/) | `MOEADUR` | Adjust weights when progress stalls and refine clusters of solutions |
| [MOEA/D-URAW](https://metamoo.readthedocs.io/en/latest/methods/moead_uraw/) | `MOEADURAW` | Initialize random maximin directions and adapt them by sparsity |
| [MOEA/D-VOV](https://metamoo.readthedocs.io/en/latest/methods/moead_vov/) | `MOEADVOV` | Estimate front coverage with projected virtual objective vectors |
| [MOGWO](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mogwo.py) | `MOGWO` | Multi-objective grey wolf optimization with three archived leaders |
| [MOMBI-II](https://metamoo.readthedocs.io/en/latest/methods/mombi2/) | `MOMBI2` | Rank by the best R2 scalarization position and adapt normalization from nadir history |
| [MOPSO](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mopso.py) | `MOPSO` | Multi-objective particle swarm optimization with uniform archive sampling |
| [MOPSO with grid archive](https://metamoo.readthedocs.io/en/latest/methods/gridmopso/) | `GridMOPSO` | Sample swarm leaders by inverse occupancy of repository cells |
| [MOPSO-CD](https://metamoo.readthedocs.io/en/latest/methods/mopsocd/) | `MOPSOCD` | Use opposite tails of the crowding distribution for guidance and deletion |
| [MOSD](https://metamoo.readthedocs.io/en/latest/methods/mosd/) | `MOSD` | Seek a common descent direction by minimizing the norm of a gradient combination |
| [MP-MMEA](https://metamoo.readthedocs.io/en/latest/methods/mpmmea/) | `MPMMEA` | Evolve sparse masks across subpopulations that split and merge |
| [MPSO-D](https://metamoo.readthedocs.io/en/latest/methods/mpsod/) | `MPSOD` | Combine swarm and differential moves within decomposed objective regions |
| [MSCEA](https://metamoo.readthedocs.io/en/latest/methods/mscea/) | `MSCEA` | Evolve a helper problem with separate constraint boundaries |
| [MSCMO](https://metamoo.readthedocs.io/en/latest/methods/mscmo/) | `MSCMO` | Introduce complex constraints according to observed feasibility rates |
| [MSEA](https://metamoo.readthedocs.io/en/latest/methods/msea/) | `MSEA` | Switch steady-state selection between convergence, spacing and joint improvement |
| [MSKEA](https://metamoo.readthedocs.io/en/latest/methods/mskea/) | `MSKEA` | Combine single-coordinate probes, front variation and elite mask votes in stages |
| [MSOPS-II](https://metamoo.readthedocs.io/en/latest/methods/msops2/) | `MSOPS2` | Generate target directions and compare solutions with their best valid competitors |
| [MTCMO](https://metamoo.readthedocs.io/en/latest/methods/mtcmo/) | `MTCMO` | Tighten an auxiliary violation limit while solving the main task |
| [MTS](https://metamoo.readthedocs.io/en/latest/methods/mts/) | `MTS` | Grade three local searches along competing trajectories |
| [MultiObjectiveEGO](https://metamoo.readthedocs.io/en/latest/methods/multiobjectiveego/) | `MultiObjectiveEGO` | Fit a local achievement scalarization surrogate along successive reference rays |
| [MyO-DEMR](https://metamoo.readthedocs.io/en/latest/methods/myodemr/) | `MyODEMR` | Restrict differential mutation per coordinate and fill a front from shifted simplex targets |
| [NBLEA](https://metamoo.readthedocs.io/en/latest/methods/nblea/) | `NBLEA` | Nest a follower search inside a leader search |
| [NMPSO](https://metamoo.readthedocs.io/en/latest/methods/nmpso/) | `NMPSO` | Balance convergence and shifted density in a hybrid particle and genetic search |
| [NNIA](https://metamoo.readthedocs.io/en/latest/methods/nnia/) | `NNIA` | Clone sparsely surrounded nondominated solutions in proportion to crowding |
| [NSDE](https://metamoo.readthedocs.io/en/latest/variants/) | `NSDE` | Differential evolution with rank and crowding |
| [NSDE-R](https://metamoo.readthedocs.io/en/latest/variants/) | `NSDER` | Differential evolution with reference directions |
| [NSGA-I](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_nsga1.py) | `NSGA1` | Nondominated sorting genetic algorithm with uniform mating |
| [NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/nsga2/) | `NSGA2` | Nondominated sorting genetic algorithm with elitism, feasibility and crowding |
| [NSGA-II with current crowding distance](https://metamoo.readthedocs.io/en/latest/variants/) | `CurrentNSGA2` | Refresh crowding after each deletion |
| [NSGA-II+ARSBX](https://metamoo.readthedocs.io/en/latest/methods/nsga2arsbx/) | `NSGA2ARSBX` | Adapt the share of simulated binary crossovers performed in principal coordinates |
| [NSGA-II-conflict](https://metamoo.readthedocs.io/en/latest/methods/conflictnsga2/) | `ConflictNSGA2` | Cycle between global selection and objective subspaces formed by correlation conflict |
| [NSGA-II-DTI](https://metamoo.readthedocs.io/en/latest/methods/nsga2dti/) | `NSGA2DTI` | Optimize mean effective objectives over perturbations of each design |
| [NSGA-II-SDR](https://metamoo.readthedocs.io/en/latest/methods/nsga2sdr/) | `NSGA2SDR` | Strengthen dominance by comparing convergence within adaptive angular niches |
| [NSGA-III](https://metamoo.readthedocs.io/en/latest/methods/nsga3/) | `NSGA3` | Nondominated sorting genetic algorithm with reference-direction niching |
| [NSLS](https://metamoo.readthedocs.io/en/latest/methods/nsls/) | `NSLS` | Search in opposite coordinate directions and keep distant trade-offs |
| [one-by-one EA](https://metamoo.readthedocs.io/en/latest/methods/onebyoneea/) | `OneByOneEA` | Select one point at a time and defer neighbors and dominated points |
| [OSP-NSDE](https://metamoo.readthedocs.io/en/latest/methods/ospnsde/) | `OSPNSDE` | Objective-space prediction for nondominated differential evolution |
| [ParEGO](https://metamoo.readthedocs.io/en/latest/methods/parego/) | `ParEGO` | Search for expected improvement under random augmented Chebyshev weights |
| [PB-NSGA-III](https://metamoo.readthedocs.io/en/latest/methods/pbnsga3/) | `PBNSGA3` | Use a Pareto front of convergence and novelty to select expensive evaluations |
| [PB-RVEA](https://metamoo.readthedocs.io/en/latest/methods/pbrvea/) | `PBRVEA` | Pareto-rank trial points by predicted convergence and novelty |
| [PC-SAEA](https://metamoo.readthedocs.io/en/latest/methods/pcsaea/) | `PCSAEA` | Pairwise comparison surrogates for expensive optimization |
| [PeEA](https://metamoo.readthedocs.io/en/latest/methods/peea/) | `PeEA` | Estimate front curvature and reward solutions separated by dimensional margin |
| [PESA-II](https://metamoo.readthedocs.io/en/latest/methods/pesa2/) | `PESA2` | Choose occupied objective cells before choosing parents |
| [PICEA-g](https://metamoo.readthedocs.io/en/latest/methods/piceag/) | `PICEAg` | Coevolve candidate solutions and aspirational objective vectors |
| [PM-MOEA](https://metamoo.readthedocs.io/en/latest/methods/pmmoea/) | `PMMOEA` | Mine upper and lower activity patterns to guide sparse offspring |
| [POCEA](https://metamoo.readthedocs.io/en/latest/methods/pocea/) | `POCEA` | Generate paired offspring from reference-vector neighborhoods |
| [PPS](https://metamoo.readthedocs.io/en/latest/methods/pps/) | `PPS` | Push without constraints, then pull toward feasibility |
| [PREA](https://metamoo.readthedocs.io/en/latest/methods/prea/) | `PREA` | Estimate a promising region using directed relative improvements |
| [r-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/rnsga2/) | `RNSGA2` | Refine Pareto ties by weighted distance to aspiration points |
| [REMO](https://metamoo.readthedocs.io/en/latest/methods/remo/) | `REMO` | Expensive optimization by relation learning and prediction |
| [RGA-M1-2](https://metamoo.readthedocs.io/en/latest/methods/rgam12/) | `RGAM12` | Model objectives and individual constraint violations with Kriging |
| [RGA-M2-2](https://metamoo.readthedocs.io/en/latest/methods/rgam22/) | `RGAM22` | Combine normalized violations into one Kriging response |
| [RM-MEDA](https://metamoo.readthedocs.io/en/latest/methods/rmmeda/) | `RMMEDA` | Sample locally linear models of the Pareto set |
| [RMOEA-DVA](https://metamoo.readthedocs.io/en/latest/methods/rmoeadva/) | `RMOEADVA` | Separate coordinates by sensitivity to perturbation ranks |
| [RPD-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/rpdnsga2/) | `RPDNSGA2` | Refine nondominated layers by PBI competition within reference directions |
| [RPEA](https://metamoo.readthedocs.io/en/latest/methods/rpea/) | `RPEA` | Shift sparsely populated front points and match survivors to the resulting targets |
| [RSEA](https://metamoo.readthedocs.io/en/latest/methods/rsea/) | `RSEA` | Balance convergence and diversity on a two-dimensional radial grid |
| [RVEA](https://metamoo.readthedocs.io/en/latest/methods/rvea/) | `RVEA` | Select one representative per occupied reference vector by angle-penalized distance |
| [RVEA-iGNG](https://metamoo.readthedocs.io/en/latest/methods/rveaigng/) | `RVEAiGNG` | Adapt reference vectors by learning the occupied front geometry |
| [RVEAa](https://metamoo.readthedocs.io/en/latest/methods/rveaa/) | `RVEAa` | Regenerate empty reference directions to explore irregular fronts |
| [S-CDAS](https://metamoo.readthedocs.io/en/latest/methods/scdas/) | `SCDAS` | Refine each Pareto layer using self-controlled dominance areas |
| [S-ECSO](https://metamoo.readthedocs.io/en/latest/methods/secso/) | `SECSO` | Promote sparse decisions before competitions among three sub-swarms |
| [S-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/snsga2/) | `SNSGA2` | Sample sparse stripes and vary values separately from zero patterns |
| [S3-CMA-ES](https://metamoo.readthedocs.io/en/latest/methods/s3cmaes/) | `S3CMAES` | Optimize interaction groups with small covariance-adapting subpopulations |
| [SGEA](https://metamoo.readthedocs.io/en/latest/methods/sgea/) | `SGEA` | Combine steady-state updates and generational elitism in changing environments |
| [SGECF](https://metamoo.readthedocs.io/en/latest/methods/sgecf/) | `SGECF` | Sparsity-guided elitist coevolution |
| [SIBEA](https://metamoo.readthedocs.io/en/latest/methods/sibea/) | `SIBEA` | Iteratively remove the least valuable indicator contributor at the worst dominance rank |
| [SIBEA-kEMOSS](https://metamoo.readthedocs.io/en/latest/methods/sibea_kemoss/) | `SIBEAkEMOSS` | Periodically select a small objective subset for SIBEA |
| [SLMEA](https://metamoo.readthedocs.io/en/latest/methods/slmea/) | `SLMEA` | Cluster sparse decision masks by activation patterns |
| [SMEA](https://metamoo.readthedocs.io/en/latest/methods/smea/) | `SMEA` | Learn neighbourhoods in decision space with a self-organizing map |
| [SMOA](https://metamoo.readthedocs.io/en/latest/methods/smoa/) | `SMOA` | Infer missing designs from a sampled front |
| [SMPSO](https://metamoo.readthedocs.io/en/latest/methods/smpso/) | `SMPSO` | Constrict particle speeds and limit each component to half its search range |
| [SMS-EGO](https://metamoo.readthedocs.io/en/latest/methods/smsego/) | `SMSEGO` | Use optimistic Kriging predictions to maximize S-metric improvement |
| [SMS-EMOA](https://metamoo.readthedocs.io/en/latest/methods/smsemoa/) | `SMSEMOA` | Delete the smallest exclusive hypervolume contributor on the worst front |
| [SparseEA](https://metamoo.readthedocs.io/en/latest/methods/sparseea/) | `SparseEA` | Learn which variables to activate using one-coordinate probes |
| [SparseEA2](https://metamoo.readthedocs.io/en/latest/methods/sparseea2/) | `SparseEA2` | Link ordered group mutation to sparse mask updates |
| [SPEA-R](https://metamoo.readthedocs.io/en/latest/methods/spear/) | `SPEAR` | Local and global strength in angular subregions |
| [SPEA2](https://metamoo.readthedocs.io/en/latest/methods/spea2/) | `SPEA2` | Strength Pareto evolutionary algorithm with lexicographic archive truncation |
| [SPEA2+](https://metamoo.readthedocs.io/en/latest/variants/) | `SPEA2Plus` | Remove dominated candidates by strength and distance |
| [SPEA2+SDE](https://metamoo.readthedocs.io/en/latest/methods/spea2_sde/) | `SPEA2SDE` | Shifted neighborhood density for many-objective SPEA2 |
| [SRA](https://metamoo.readthedocs.io/en/latest/methods/sra/) | `SRA` | Stochastically rank solutions by additive epsilon and shift-based density |
| [SSCEA](https://metamoo.readthedocs.io/en/latest/methods/sscea/) | `SSCEA` | Vary convergence and diversity subspaces using two archives |
| [t-DEA](https://metamoo.readthedocs.io/en/latest/methods/theta_dea/) | `ThetaDEA` | Rank candidates within reference clusters using theta dominance |
| [TiGE-2](https://metamoo.readthedocs.io/en/latest/methods/tige2/) | `TiGE2` | Rank proximity and crowding before trading their joint rank against constraint violation |
| [ToP](https://metamoo.readthedocs.io/en/latest/methods/top/) | `ToP` | Start from a constrained scalar search and then diversify by Pareto rank |
| [TPCMaO](https://metamoo.readthedocs.io/en/latest/methods/tpcmao/) | `TPCMaO` | Transfer feasible solutions between populations and relax a third search |
| [TriMOEA-TA&R](https://metamoo.readthedocs.io/en/latest/methods/trimoeatar/) | `TriMOEATAR` | Recombine locally converged decisions with a diverse trade-off archive |
| [TriP](https://metamoo.readthedocs.io/en/latest/methods/trip/) | `TriP` | Combine push–pull decomposition with two cooperating genetic populations |
| [Truthful NSGA-II](https://metamoo.readthedocs.io/en/latest/variants/) | `TruthfulNSGA2` | Use normalized Manhattan distances for crowding |
| [TS-NSGA-II](https://metamoo.readthedocs.io/en/latest/methods/tsnsga2/) | `TSNSGA2` | Switch from subregion competition to level-based directional sampling |
| [TSTI](https://metamoo.readthedocs.io/en/latest/methods/tsti/) | `TSTI` | Rank proximity, crowding and violation before constrained strength selection |
| [Two_Arch2](https://metamoo.readthedocs.io/en/latest/methods/twoarch2/) | `TwoArch2` | Couple an indicator archive with a Pareto archive spread by fractional distances |
| [URCMO](https://metamoo.readthedocs.io/en/latest/methods/urcmo/) | `URCMO` | Constrained coevolution guided by front relationships |
| [VaEA](https://metamoo.readthedocs.io/en/latest/methods/vaea/) | `VaEA` | Fill angular gaps and replace near-collinear points by better converged neighbors |
| [WOF](https://metamoo.readthedocs.io/en/latest/methods/wof/) | `WOF` | Optimize shared weights for groups of decision variables |
| [WV-MOEA-P](https://metamoo.readthedocs.io/en/latest/methods/wvmoeap/) | `WVMOEAP` | Search several preferred directions with stable matching |

<!-- optimizer-table:end -->

[Back to the top](#metamoo) · [API reference](https://metamoo.readthedocs.io/en/latest/api/) · [Source code](https://github.com/thieu1995/MetaMoo/tree/main/metamoo/algorithms) · [Suggest an algorithm](https://github.com/thieu1995/MetaMoo/issues/new)
