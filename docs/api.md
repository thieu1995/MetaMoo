# API reference

Import the public classes directly from `metamoo`. Use a positive integer `epoch`, an integer `pop_size` and the keywords `seed`, `repairer`, `verbose` and `save_history`. The minimum size depends on the method. See the [algorithm catalogue](methods/index.md) for its parameters and example.

## Problem and solutions

| Interface | Result |
| --- | --- |
| `Problem(bounds, objectives=fn, n_objs=None, tpf=None, directions=None)` | Problem with one variable or a sequence of bounds and optional reference front |
| `Problem(bounds, objectives_batch=fn)` | Evaluate an (n, d) array and return a finite (n, m) array with m ≥ 2 |
| `Problem(bounds, objectives=fn, constraints=g)` | Signed residuals per decision. Use `constraints_batch` for matrix input |
| `agent.cv`, `agent.violations` | Sum of positive residuals and the original signed residuals |
| `population.get_cv()`, `population.get_constraints()` | Violation totals and the constraint matrix in population order |
| `model.nfe_counter`, `model.nfe_per_epoch` | Total candidate evaluations and the count in the most recent update |
| `problem.generate_solution(encoded=True)` | Random encoded decision vector or native variables |
| `problem.decode_solution(x)` | Mapping from variable name to native value |
| `problem.generate_population(n_agents=100)` | Evaluated Population |
| `Agent(solution, objectives)` | One decision vector and its objective vector |
| `Population(agents)` | Group with get_solutions(), get_objectives(), get_costs() and copy() |
| `model.solve(problem, seed=None)` | List of fronts, starting with the non-dominated population members |
| `model.best_front` | List of agents from the archive or first population front |
| `model.history` | List of objective matrices when recording is enabled |

## Search strategies

Standard genetic optimizers accept `crossover` and `mutator`. With only FloatVar bounds and both operators omitted, generational genetic optimizers use bounded `SBXCrossover(lb, ub, crossover_rate=0.9, eta=15)` and `PolynomialMutator(lb, ub, mutation_rate=None, eta=20)`. The default mutation probability is 1/d per variable. MOEAD, mixed or discrete spaces and partially specified pairs keep `UniformCrossover(0.8)` and `GaussianFlipMutator(mutation_rate=0.1)` for missing operators. Changed selection and random draws mean a seed can produce different results across releases.

| Class | Additional settings |
| --- | --- |
| NSGA1, NSGA2, SPEA2 | Shared genetic options |
| NSGA3, NSDER | `n_divisions=None` adapts simplex resolution. Explicit `ref_dirs` takes precedence |
| MOEAD | `n_neighbors=None` uses the smaller of 10 and the population size |
| MOPSO | `inertia_weight=0.5`, `c1=1.5`, `c2=1.5` |
| IMOPSO | MOPSO settings plus `leader_selector=None` for Tk, or a callable returning a nonempty selection |
| MOGWO | Shared optimizer options |

See [algorithm variants](variants.md) for selection rules and constructor parameters. The DE variants and DynamicNSGA2 require at least four agents. For mixed directions see [minimizing cost and maximizing reward](directions.md).

### Specialized optimizers

| Task | Starting point | Inspect after `solve` |
| --- | --- | --- |
| Learn reference directions | [CLIA](methods/clia.md) | `rays` contains the current directions |
| Optimize costly constraints | [MGSAEA](methods/mgsaea.md) or [KTS](methods/kts.md) | `modes` identifies the policy used in each epoch |
| Compare expensive designs | [PCSAEA](methods/pcsaea.md) or [REMO](methods/remo.md) | `evaluated` lists the observations used to update the archive |
| Learn sparse masks | [MOEAPSL](methods/moeapsl.md) or [SGECF](methods/sgecf.md) | `mask` and `values` reconstruct the current decisions |
| Transfer between related problems | [MOMFEAII](methods/momfeaii.md) | `task_fronts` stores a separate front for each task |

For a full list, see the [catalogue](methods/index.md). Check the problem representation and constraint support on each method page before changing solvers.

## Operators

- Crossover classes include UniformCrossover, ArithmeticCrossover, OnePointCrossover and MultiPointsCrossover. Call `do([parent1, parent2])` to create an independent child.
- UniformFlipMutator needs `lb` and `ub`. GaussianFlipMutator accepts `loc` and `scale`. SwapMutator, InversionMutator and ScrambleMutator reorder values. Mutation changes the supplied agent in place.
- BoundRepair clips by default. CircularRepair wraps out-of-range coordinates. UniformRandomRepair and GaussianRandomRepair resample them. Pass the problem bounds when constructing a custom repairer.

## Fronts and plots

- `model.plot_pareto_front(objectives=(1, 2), show_plot=False)` returns a Matplotlib figure for two objectives. Use `save_file_path` to write a file.
- `FrontEvolutionPlot().plot(model.history, epochs=[1, 10, 20])` shows selected fronts from a run with `save_history=True` and at least 20 epochs.
- `ParallelCoordinatePlot().plot(model.best_front, objectives=None)` shows the full objective vector for each solution.
- `model.plot_convergence(reference=points)` plots inverted generational distance when a reference set is available.

See [working with Pareto fronts](solutions.md) for solution selection and plotting. For custom decisions, follow the [modeling guide](modeling.md).

## Optional example problems

`metamoo.core.benchmark` provides small examples for trying the API. `get_complex_problem()` requires `python -m pip install 'metamoo[engineering]'`. Its speed reducer model returns raw objectives only. Supply the engineering constraints yourself before using it for design.
