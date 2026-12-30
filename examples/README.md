# 💻 MetaMoo examples

Each script defines a decision problem, configures an optimizer and shows how to use the returned solutions. The numbers in the application models are illustrative. Replace them with your own data and assumptions.

## Start with a decision

From the repository root, install your checkout in a virtual environment and run

```bash
python -m pip install -e .
python examples/exam_nsga2.py --save printing.png
python examples/exam_spea2.py
```

The first script finds a set of printer speeds and shows how to choose a plan for three different throughput targets. The orange point in `printing.png` marks the lowest power draw found for at least 70 pages per minute. The second script shows how to decode integer parcel counts before calculating shipping costs and delivery days saved.

| I want to | Open | Try changing |
| --- | --- | --- |
| Minimize power and maximize output | [NSGA-II](exam_nsga2.py) | The target in `choose` after the search |
| Assign express shipping to orders | [SPEA2](exam_spea2.py) | The two routes' order limits and costs |
| Find a pickup point for three neighborhoods | [NSGA-III](exam_nsga3.py) | The coordinates and the rule for choosing a location |
| Share capacity across four services | [MOEA/D](exam_moead.py) | The neighborhood size or the service shortfall function |
| Set lamp intensities | [MOPSO](exam_mopso.py) | How strongly each lamp lights each desk |
| Place a kiosk | [MOGWO](exam_mogwo.py) | The customer and depot locations |
| Set crossover and mutation operators | [NSGA-I](exam_nsga1.py) | The editing hours and mutation rate |
| Ask a person to choose swarm leaders | [IMOPSO](exam_imopso.py) | The selection callback, or pass `--gui` for the Tk dialog |

## Choose another plan without rerunning the search

From the repository root, import `build()` to get a problem and an optimizer. Solving once lets you ask several questions about the same front.

```python
from examples.exam_nsga2 import build, choose

problem, solver = build()
solver.solve(problem)
for target in (55, 80):
    plan = choose(solver.best_front, minimum_rate=target)
    if plan is None:
        print("No plan found for", target, "pages/min")
        continue
    print("Target", target, "pages/min")
    print("Speed settings", problem.decode_solution(plan.solution))
    print("Power and output", plan.objectives)
```

Each [algorithm script](algorithms) also provides `build()`. Keep the problem and swap in a solver that supports the same decisions and constraints. For new problems, see [modeling](../docs/modeling.md) and [choosing an optimizer](../docs/choosing.md).

## Model, visualize and select

| Goal | Script | What to look for |
| --- | --- | --- |
| Constrain material and maximize yield | [NSGA-II](algorithms/exam_nsga2.py) | Check `cv` before choosing a design |
| Evaluate a matrix of designs | [Batch evaluation](exam_batch.py) | Keep input and output rows in the same order |
| Choose a portfolio of projects | [EAG-MOEA/D](algorithms/exam_eag_moead.py) | Decode the selection mask and read positive benefits |
| Rank a set of alternatives | [Decision methods](utils/exam_mcdm.py) | Set the weights and identify benefit columns |
| See the front change over time | [Front evolution](visualizer/exam_progress.py) | Choose epochs from the saved search history |
| Explore five objectives | [NSGA-III](algorithms/exam_nsga3.py) | Set `n_services` and choose the number of reference divisions |

The [visualizers](visualizer) use one-based objective indices. For example, `objectives=[1, 3]` draws columns one and three. To save a plot without opening a window, set `show_plot=False` and pass `save_file_path`.

## Specialized algorithms

| Goal | Script | What to look for |
| --- | --- | --- |
| Use a small evaluation budget | [ParEGO](algorithms/exam_parego.py) | Count initial designs and infill separately from predictions |
| Batch expensive evaluations | [EDN-ARMOEA](algorithms/exam_ednarmoea.py) | Check that only actual observations reach the archive |
| Forecast the front | [OSP-NSDE](algorithms/exam_ospnsde.py) | Check `solver.forecasts` alongside `solver.nfe_counter` to see the cost of local search |
| Learn sparse masks | [MOEA-PSL](algorithms/exam_moeapsl.py) | Inspect how the latent crossover probability `solver.rho` has changed from 0.5 |
| Share variation across variables | [GLMO](algorithms/exam_glmo.py) | Change `grouping` between `ordered`, `consecutive` and `random` |
| Model expensive constraints | [MGSAEA](algorithms/exam_mgsaea.py) | Print `solver.modes` to see when constraint predictions begin |
| Inspect archive sampling rules | [KTA2](algorithms/exam_kta2.py) | Check the sizes of the convergence and diversity archives, `ca` and `da` |
| Find knee points | [KnEA](algorithms/exam_knea.py) | Match `solver.knees` to the order of `solver.pop.agents` |
| Perturb uncertain inputs | [MOEA-RE](algorithms/exam_moeare.py) | Find the nominal outputs and perturbed sums in `solver.records` |
| Explore two constrained populations | [c-DPEA](algorithms/exam_cdpea.py) | Inspect `solver.pop.get_cv()` and `solver.auxiliary.get_cv()` |
| Inspect sparse decisions | [SparseEA2](algorithms/exam_sparseea2.py) | Inspect `solver.mask` beside `solver.values` |
| Choose features on fixed validation data | [DAEA](algorithms/exam_daea.py) | Keep the same data split for every mask |
| Track a moving target | [DNSGA2](algorithms/exam_dnsga2.py) and [SGEA](algorithms/exam_sgea.py) | Reset the environment at epoch zero and check `solver.changes` |
| Keep alternatives at equal cost | [CMMO](algorithms/exam_cmmo.py) and [HREA](algorithms/exam_hrea.py) | Count designs on both sides of the origin |
| Search in fewer dimensions | [LCSA](algorithms/exam_lcsa.py) and [WOF](algorithms/exam_wof.py) | Include evaluations in the reduced space in the budget |
| Reuse an existing decision matrix | [SMOA](algorithms/exam_smoa.py) and [I-SMOA](algorithms/exam_ismoa.py) | Initial designs are evaluated again. Inspect the sorted decisions after infill |
| Solve two tasks at once | [MO-MFEA-II](algorithms/exam_momfeaii.py) | Read one front per task and inspect the final transfer matrix |
| Model constraint violations | [RGA-M1-2](algorithms/exam_rgam12.py) and [RGA-M2-2](algorithms/exam_rgam22.py) | Choose between separate and aggregate constraint models |
| Try local search | [MTS](algorithms/exam_mts.py) and [NSLS](algorithms/exam_nsls.py) | Check the cost of a grid search in `solver.nfe_counter` |
| Specify regions of interest | [WV-MOEA-P](algorithms/exam_wvmoeap.py) | Give each group its own row of weights in objective order |

See the [algorithm catalogue](../docs/methods/index.md) for per-method parameters, papers and implementation details. The [test guide](../tests/README.md) explains how to run the full set of scripts without a display.
