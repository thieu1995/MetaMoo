# User guide

[Compare MetaMoo and pymoo](benchmark.md) on ZDT and DTLZ or explore the [nine algorithms in development](variants.md).

## Model a problem

Pass a callable to `Problem(bounds, objectives=...)` or subclass `Problem` and override `objectives(self, x)`. It receives a flat encoded NumPy array and must return a finite vector of at least two values. MetaMoo infers its length on the first evaluation. Supply `n_objs` to declare it in advance. Reading an unknown `n_objs` before solving triggers one probe evaluation.

The released 0.1.0 optimizer minimizes every component. With a reward and a cost, return `(-reward, cost)`. For development versions see [mixed objectives](directions.md). Bounds are enforced. General inequality and equality constraints require user-defined repair or penalties in this release.

```python
from metamoo import FloatVar, IntegerVar, Problem, NSGA2

class Design(Problem):
    def objectives(self, x):
        design = self.decode_solution(x)
        n, r = design["count"], design["radius"]
        return n * r, 1 / (n * r**2)

problem = Design([IntegerVar(1, 8, name="count"), FloatVar(0.1, 2, name="radius")])
model = NSGA2(30, 40, seed=7)
model.solve(problem)
print(problem.decode_solution(model.best_front[0].solution))
```

Use distinct names for multiple bounds. Integer, binary, Boolean and categorical decisions should be decoded before use. `StringVar`, `MixedSetVar` and `PermutationVar` encode labels. Transfer variables apply stochastic transfer during repair. Match operators to the representation. For permutations, prefer swap, inversion or scramble mutation.

## Run and reproduce

- `solve(problem, seed=None)` starts afresh and returns lists of agents by rank. `pop.get_solutions()` and `pop.get_objectives()` return matrices in population order.
- The seed supplied to solve takes precedence over the optimizer seed, followed by the problem seed. With none supplied a fresh entropy source is used. Explicit operator seeds override their derived streams.
- Use a nonnegative integer and record Python, package versions, objective code, input data, operator settings and the seed. Exact reproducibility assumes the same numerical environment and deterministic user code. Repeat human choices using an IMOPSO callback.
- `nfe_counter` counts evaluations during solve. With fixed-size algorithms the expected count is `pop_size * (epoch + 1)`. `verbose=True` prints one summary per epoch.
- `fronts_sorted[0]` is the first population front. `best_front` uses the bounded external archive in MOPSO, IMOPSO, MOGWO and MOEAD. SPEA2 uses its survivor population as the mating archive.

## Many objectives

```python
from metamoo import NSGA3, ParallelCoordinatePlot
from metamoo.core.benchmark import get_dtlz2_problem

model = NSGA3(epoch=20, pop_size=70, n_divisions=4, seed=0)
model.solve(get_dtlz2_problem(n_objs=5))
ParallelCoordinatePlot(show_plot=False, save_file_path="axes.png").plot(
    model.best_front[:8], objectives=None
)
```

For M objectives and H divisions, NSGA3 constructs binomial(M + H − 1, H) directions. Keep H small as M grows. MOEAD uses exactly one weight vector per population member. Set `n_neighbors` between two and the population size. The implementations use dense pairwise matrices and are intended for moderate populations.

## Visualize and evaluate

```python
from metamoo import SPEA2, FrontEvolutionPlot
from metamoo.core.benchmark import get_zdt1_problem

problem = get_zdt1_problem()
model = SPEA2(epoch=30, pop_size=50, seed=42, save_history=True)
model.solve(problem)
model.plot_pareto_front(save_file_path="front.png")
model.plot_convergence(save_file_path="igd.pdf")
FrontEvolutionPlot(save_file_path="progress.png").plot(model.history, problem.tpf)
```

History stores a best-front objective matrix per epoch. IGD averages the nearest distance from reference points to solutions. For problems without `tpf`, pass `reference=...` to `plot_convergence`. Use a common scale and reference when comparing runs. `metamoo.utils.evaluator` also provides `gamma_metric` in the reverse direction and two-objective `delta_metric` for spread.

Plots accept matrices, populations or lists of agents. Use one-based objective indices. Specify a file extension for a single output, or use a stem and `file_exts=(".png", ".pdf")`. Set `show_plot=True` for interactive display. The returned figure can be customized and saved again.

| Task | Plot |
| --- | --- |
| Compare front approximations | ParetoFrontPlot.compare, FrontEvolutionPlot |
| Track IGD | ConvergencePlot |
| Inspect two or three columns | ScatterPlot |
| Compare many columns | ParallelCoordinatePlot, RadarPlot, HeatmapPlot |
| Inspect distributions | HistogramPlot |
| Plot a function or triangulated front | SurfacePlot, TradeOffPlot |

For decision support, see [nine ranking examples](https://github.com/thieu1995/MetaMoo/blob/main/examples/utils/exam_mcdm.py). Each method returns `((index, row), details)`. Criteria are costs by default. Restore the original reward sign before marking a criterion as a benefit.

## Algorithm conventions and references

The NSGA family uses uniform parent sampling. NSGA1 is an elitist rank variant. NSGA2 and NSGA3 differ in environmental selection. The swarm variants use bounded crowding-based archives and sample archive leaders uniformly. Treat these as implementation choices when reproducing papers.

- [Zitzler, Laumanns and Thiele, SPEA2 (2001)](https://www.research-collection.ethz.ch/entities/publication/f42ec779-578b-4233-82d6-4034fa9a44f4)
- [Zhang and Li, MOEA/D (2007)](https://doi.org/10.1109/TEVC.2007.892759)
- [Examples](https://github.com/thieu1995/MetaMoo/tree/main/examples) · [Development](development.md) · [ChangeLog](https://github.com/thieu1995/MetaMoo/blob/main/ChangeLog.md)
