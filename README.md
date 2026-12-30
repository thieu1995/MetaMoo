# MetaMoo

[![CI](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/metamoo?logo=pypi&logoColor=white)](https://pypi.org/project/metamoo/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://github.com/thieu1995/MetaMoo/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/thieu1995/MetaMoo/blob/main/LICENSE)

MetaMoo is a Python library for multi-objective and many-objective optimization. Define a vector of objectives, search for non-dominated solutions and inspect the trade-offs between them.

## 🧪 Development for 0.3.0

The [algorithm catalogue](docs/methods/index.md) links each method to its paper, implementation notes, tests and a runnable example. Install this checkout to try the development API.

## 📊 Benchmarks

[Read the 30-seed comparison with pymoo](https://metamoo.readthedocs.io/en/latest/results/). The report covers ZDT1–6 and DTLZ1–7, plus DTLZ1–4 with 5, 8, 10 and 15 objectives. It includes hypervolume, IGD, runtime, paired Wilcoxon tests and replay instructions.

[Version 0.2.0](https://metamoo.readthedocs.io/en/latest/variants/) adds nine algorithms, mixed objective directions and batch evaluation. Pass `objectives_batch` to evaluate a matrix of candidate solutions in one call. See the [batch example](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_batch.py).

## 📦 Installation

```bash
python -m pip install metamoo
```

To work from a checkout, run `python -m pip install -e ".[test]"` in the repository root. Python 3.8 or newer is required.

## 🚀 First run

Find the trade-off between squared distance to zero and squared distance to one.

```python
from metamoo import FloatVar, NSGA2, Problem

problem = Problem(
    bounds=FloatVar(lb=-2, ub=3),
    objectives=lambda x: (x[0] ** 2, (x[0] - 1) ** 2),
)
model = NSGA2(epoch=40, pop_size=60, seed=42)
fronts = model.solve(problem)
for agent in fronts[0][:3]:
    print(agent.solution, agent.objectives)
model.plot_pareto_front(save_file_path="front.png")
```

By default all objectives are minimized. Use [mixed directions](https://metamoo.readthedocs.io/en/latest/directions/) such as `directions=("min", "max")` to maximize the second objective while preserving its original sign. Each row of the first front is a trade-off in the final population. Use `model.best_front` for the external archive when the algorithm maintains one.

## 🧭 Algorithms

| Class | Search and selection |
| --- | --- |
| NSGA1 | Elitist rank selection with random ties |
| NSGA2 | Front-wise crowding distance |
| NSGA3 | Reference-direction niching for many objectives |
| SPEA2 | Strength fitness and nearest-neighbor truncation |
| MOEAD | Weighted Tchebycheff decomposition and neighborhood replacement |
| MOPSO | Particle swarm with a bounded non-dominated archive |
| MOGWO | Grey wolf search guided by archive members |
| IMOPSO | Interactive or programmatic leader selection |
| SPEA2Plus | Iterative completion of the SPEA2 archive |
| BalancedNSGA2, TruthfulNSGA2 | Balanced tie breaking or truthful crowding |
| CurrentNSGA2, DynamicNSGA2 | Recomputed crowding with fixed or growing population |
| NSDE, GDE3, NSDER | Differential evolution with three survival rules |
| AGEMOEA2 | Geometry-based selection on the estimated front |

## 📈 Inspect convergence

![NSGA-II approaches the analytical ZDT1 front at four recorded epochs](https://raw.githubusercontent.com/thieu1995/MetaMoo/main/docs/zdt1.png)

The [progress example](https://github.com/thieu1995/MetaMoo/blob/main/examples/visualizer/exam_progress.py) records the front at each epoch and plots inverted generational distance (IGD). Smaller IGD means that reference points are closer to the approximation.

## 📚 Resources

- [User guide and API](https://github.com/thieu1995/MetaMoo/blob/main/docs/README.md)
- [Runnable examples](https://github.com/thieu1995/MetaMoo/tree/main/examples)
- [Contributing and releases](https://github.com/thieu1995/MetaMoo/blob/main/docs/development.md)
- [ChangeLog](https://github.com/thieu1995/MetaMoo/blob/main/ChangeLog.md) · [Code of conduct](https://github.com/thieu1995/MetaMoo/blob/main/CODE_OF_CONDUCT.md)
