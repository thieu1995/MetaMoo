# Working with Pareto fronts

## Read the results

`model.solve(problem)` returns the final population grouped into nondominated layers. Use `model.best_front` to work with the optimizer's recommended set. A swarm's archive may contain designs that no longer belong to the final swarm.

| Attribute | Meaning |
| --- | --- |
| `solution` on an agent | Encoded decision vector. Use `problem.decode_solution(agent.solution)` to recover named variables. |
| `objectives` on an agent | Raw objective values, including positive rewards |
| `cv` on an agent | Sum of positive constraint residuals. Zero means feasible. |
| `model.pop.get_objectives()` | Matrix of the final population's raw objective vectors |
| `model.history` | One front of objective values per epoch when `save_history=True` |
| `model.nfe_counter` | Total number of designs evaluated during the run |

## Choose a compromise

A solution's position in the list carries no preference. Start by filtering out infeasible designs. Then use limits or priorities in the original units. Here we choose the pickup point that minimizes the longest walk among the returned plans.

```python
import numpy as np
from metamoo import FloatVar, NSGA3, Problem

districts = np.array([[0., 0.], [4., 0.], [1., 3.]])
task = Problem(
    FloatVar([0, 0], [4, 3], name="location"),
    objectives=lambda x: np.linalg.norm(districts - x, axis=1),
)
model = NSGA3(30, 45, n_divisions=8, seed=10, save_history=True)
model.solve(task)
site = min(model.best_front, key=lambda a: max(a.objectives))
print("Pickup location", task.decode_solution(site.solution))
print("Longest walk in km", max(site.objectives))
model.plot_pareto_front(objectives=(1, 3), show_plot=False, save_file_path="front.png")
```

The choice above works because all three objectives are distances in kilometers. If units differ, first specify acceptable thresholds or normalize according to application priorities. A two-axis projection can hide trade-offs with omitted objectives.

## Visualize your search

Plots accept matrices, populations or lists of agents. Use one-based objective indices. Specify a file extension for a single output, or use a stem and `file_exts=(".png", ".pdf")`. Set `show_plot=True` for interactive display. The returned figure can be customized and saved again.

| Task | Plot |
| --- | --- |
| Compare front approximations | ParetoFrontPlot.compare, FrontEvolutionPlot |
| Track IGD | ConvergencePlot |
| Inspect two or three columns | ScatterPlot |
| Compare many columns | ParallelCoordinatePlot, RadarPlot, HeatmapPlot |
| Inspect distributions | HistogramPlot |
| Plot a function or triangulated front | SurfacePlot, TradeOffPlot |

In [the surface example](https://github.com/thieu1995/MetaMoo/blob/main/examples/visualizer/exam_surface.py), `n_z_point` sets the number of points per axis used to evaluate the height function and draw contours. To draw a coarser surface while keeping the contours detailed, pass `rcount=25, ccount=25` to `SurfacePlot.plot`. Alternatively, `rstride=4, cstride=4` selects every fourth row and column. Both settings retain the outer edges.

For decision support, see [nine ranking examples](https://github.com/thieu1995/MetaMoo/blob/main/examples/utils/exam_mcdm.py). Each method returns `((index, row), details)`. Criteria are costs by default. Use original objectives for benefit criteria. Restore the sign only if you negated a reward manually.

To view the search over time, use [the history example](https://github.com/thieu1995/MetaMoo/blob/main/examples/visualizer/exam_progress.py). The optional `plot_convergence` method computes inverted generational distance when you supply `reference=...` or a known front as `problem.tpf`. Plotting the returned solutions requires no reference data.

## Run and reproduce

- `solve(problem, seed=None)` starts afresh and returns lists of agents by rank. `pop.get_solutions()` and `pop.get_objectives()` return matrices in population order.
- The seed supplied to solve takes precedence over the optimizer seed, followed by the problem seed. With none supplied a fresh entropy source is used. Explicit operator seeds override their derived streams.
- Use a nonnegative integer and record Python, package versions, objective code, input data, operator settings and the seed. Exact reproducibility assumes the same numerical environment and deterministic user code. Repeat human choices using an IMOPSO callback.
- `nfe_counter` counts evaluations during solve. For standard generational NSGA-II the expected count is `pop_size * (epoch + 1)`. `verbose=True` prints one summary per epoch.
- `model.fronts_sorted[0]` is the first population front. `model.best_front` uses the bounded external archive in MOPSO, IMOPSO, MOGWO and MOEAD. SPEA2 uses its survivor population as the mating archive.
