# 🧪 MetaMoo examples

Install the checkout once, then launch any script from the repository root.

```bash
python -m pip install -e .
python examples/algorithms/exam_nsga2.py
```

## Pick a starting point

| Goal | Script | What to watch |
| --- | --- | --- |
| Model a constraint and maximize one output | [NSGA-II](algorithms/exam_nsga2.py) | Check `cv` before choosing a design |
| Replace a Python loop with a matrix evaluation | [Batch evaluation](exam_batch.py) | The input and output row order must agree |
| Choose a portfolio of projects | [EAG-MOEA/D](algorithms/exam_eag_moead.py) | Decode binary selections and preserve the original benefit sign |
| Choose among competing solutions | [Decision methods](utils/exam_mcdm.py) | Set the weights and identify benefit columns |
| Compare convergence and spread | [Front evolution](visualizer/exam_progress.py) | Compare recorded approximations with the ZDT1 reference |
| Search five objectives | [NSGA-III](algorithms/exam_nsga3.py) | Change `n_objs`, population size and reference divisions together |
| Use a small evaluation budget | [ParEGO](algorithms/exam_parego.py) | Count initial designs and infill separately from predictions |
| Batch expensive evaluations | [EDN-ARMOEA](algorithms/exam_ednarmoea.py) | Check that only actual observations reach the archive |
| Forecast the front | [OSP-NSDE](algorithms/exam_ospnsde.py) | Check `solver.forecasts` alongside `solver.nfe_counter` to see the cost of local search |
| Learn sparse masks | [MOEA-PSL](algorithms/exam_moeapsl.py) | Compare the final `solver.rho` with its initial value of 0.5 |
| Share variation across variables | [GLMO](algorithms/exam_glmo.py) | Change `grouping` between `ordered`, `consecutive` and `random` |
| Model expensive constraints | [MGSAEA](algorithms/exam_mgsaea.py) | Print `solver.modes` to see when constraint predictions begin |
| Compare archive sampling rules | [KTA2](algorithms/exam_kta2.py) | Check the sizes of the convergence and diversity archives, `ca` and `da` |
| Find knee points | [KnEA](algorithms/exam_knea.py) | Match `solver.knees` to the order of `solver.pop.agents` |
| Perturb uncertain inputs | [MOEA-RE](algorithms/exam_moeare.py) | Compare nominal outputs with the sums stored in `solver.records` |
| Explore two constrained populations | [c-DPEA](algorithms/exam_cdpea.py) | Compare `solver.pop.get_cv()` and `solver.auxiliary.get_cv()` |
| Inspect sparse decisions | [SparseEA2](algorithms/exam_sparseea2.py) | Inspect `solver.mask` beside `solver.values` |
| Pick swarm leaders manually | [IMOPSO](exam_imopso.py) | Add `--gui` for the Tk dialog. The default uses a callback |
| Choose features on fixed validation data | [DAEA](algorithms/exam_daea.py) | Keep the same data split for every mask |
| Track a moving target | [DNSGA2](algorithms/exam_dnsga2.py) and [SGEA](algorithms/exam_sgea.py) | Reset the environment at epoch zero and check `solver.changes` |
| Keep alternatives at equal cost | [CMMO](algorithms/exam_cmmo.py) and [HREA](algorithms/exam_hrea.py) | Count designs on both sides of the origin |
| Search in fewer dimensions | [LCSA](algorithms/exam_lcsa.py) and [WOF](algorithms/exam_wof.py) | Include evaluations in the reduced space in the budget |
| Reuse an existing decision matrix | [SMOA](algorithms/exam_smoa.py) and [I-SMOA](algorithms/exam_ismoa.py) | Initial designs are evaluated again. Compare the sorted decisions after batch or sequential infill |
| Solve two tasks at once | [MO-MFEA-II](algorithms/exam_momfeaii.py) | Read one front per task and inspect the final transfer matrix |
| Model constraint violations | [RGA-M1-2](algorithms/exam_rgam12.py) and [RGA-M2-2](algorithms/exam_rgam22.py) | Hold the seed and budget fixed to compare separate and aggregate models |
| Try local search | [MTS](algorithms/exam_mts.py) and [NSLS](algorithms/exam_nsls.py) | Compare actual evaluations. A single grid search may perform many calls |
| Specify regions of interest | [WV-MOEA-P](algorithms/exam_wvmoeap.py) | Give each group its own row of weights in objective order |

See the [full catalogue](../docs/methods/index.md) for citations and per-method parameters.

## Reuse a configuration

The scripts in [algorithms](algorithms) expose `build()`. Import the function from a local checkout to edit a solver or run another seed without copying the problem.

```python
from examples.algorithms.exam_nsga2 import build

problem, solver = build()
for seed in (0, 1, 2):
    solver.solve(problem, seed=seed)
    feasible = [a for a in solver.best_front if a.cv == 0]
    print(seed, solver.nfe_counter, len(feasible))
```

The example budgets keep each demonstration short. For comparisons, record `nfe_counter`, use several seeds and measure both spread and convergence. A front can contain repeated objective vectors, particularly when distinct decisions yield the same costs.

## Read the plots

The [visualizer scripts](visualizer) use one-based objective indices. For example, `objectives=[1, 3]` draws columns one and three. To save a plot on a server, set `show_plot=False` and pass a distinct `save_file_path` for each figure. To run all scripts without a display on macOS or Linux, install `.[test]` and use `MPLBACKEND=Agg python -m pytest -q tests/test_examples.py`.
