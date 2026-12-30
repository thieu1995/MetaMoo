# ChangeLog

## 0.3.0.dev0 — In development

- Add a [method catalogue](docs/methods/index.md) with references, comparison notes and runnable examples for the algorithm review.

## 0.2.0 — 2026-12-29

### Evaluation and performance

- Add optional `Problem(objectives_batch=...)` for (candidates, variables) matrices and validate finite, consistent objective rows. The counter still counts individual solutions. MOEA/D keeps its immediate replacement schedule.
- Sort two-objective fronts with a stable O(n log n) sweep. For higher dimensions, stop ranking survivor pools after the splitting front. Preserve tied objective vectors.
- Vectorize donor sampling, binomial crossover and GDE3 competition. Reuse MOEA/D neighborhood costs and SPEA2 archive distances. Use round-based reference niching.
- Guard AGE-MOEA-II against nearly singular intercepts found during DTLZ4 benchmarking.

### Defaults and compatibility

- Use bounded SBX and polynomial mutation on continuous generational genetic searches. Retain the previous operator pair for MOEA/D and non-continuous problems. Explicit operator choices still take precedence.
- Add rank and crowding tournaments for NSGA-II and rank tournaments for NSGA-III. A fixed seed reproduces a run within the same configuration and environment. Trajectories can change across versions.
- Accept explicit `ref_dirs` in NSGA3 and NSDER. Automatic lattice resolution now limits the number of default directions for high objective counts. Set `n_divisions=10` to request the old resolution.

### Algorithms and problem modeling

- Add mixed minimization and maximization via `Problem(directions=...)`. Agent objectives and plots retain natural values. Use `Agent.costs` or `Population.get_costs()` for minimization coordinates.
- Add AGE-MOEA-II, SPEA2+, Balanced NSGA-II, Truthful NSGA-II, current crowding NSGA-II and Dynamic NSGA-II with evaluation-based growth.
- Add NSDE, GDE3 and NSDE-R for differential evolution with crowding, pairwise competition or reference-direction survival.

### Validation and benchmarks

- Publish 30-seed ZDT and DTLZ comparisons against pymoo, with raw measurements, reference sets, archived fronts and scripts for pfevaluator replay. Benchmark dependencies stay outside the library.
- Add 17,700 measured runs for the 0.2.0 comparison, including DTLZ1–4 at 5, 8, 10 and 15 objectives. Report exact paired Wilcoxon tests with Holm correction and separate Monte Carlo HV estimates from exact HV. [Read the full report](https://metamoo.readthedocs.io/en/latest/results/).
- Extend automated checks for geometry, tied objectives, duplicate vectors, phase boundaries, differential donors and equivalence to explicitly negated objectives.

## 0.1.0 — 2026-12-29

First packaged release of MetaMoo for Python 3.8 and newer.

### Algorithms

- Include the NSGA1, NSGA2, NSGA3, MOPSO, MOGWO and IMOPSO implementations from the research code.
- Add SPEA2 with dominance strength, nearest-neighbor density, binary tournaments and lexicographic archive truncation.
- Add MOEA/D with neighborhood mating, ideal-point updates and weighted Tchebycheff replacement.
- Add configurable DTLZ2 alongside ZDT1, ZDT2, a three-objective example and the optional speed reducer problem.

### Reliability and API changes

- Reset the optimizer, variable and operator random streams on each solve. Accept a per-call seed, including zero.
- Validate finite objective vectors and their length at evaluation. Lambdas, callable objects and NumPy arrays work without inspecting Python source.
- Count initial evaluations, reset counters on reuse and expose best_front and optional objective history.
- Share variation across genetic optimizers and velocity updates across swarm variants. Provide default crossover and mutation.
- Copy skipped crossover parents, fix multi-point slicing, order mutation cuts and respect the requested Gaussian repair scale.
- Use per-front crowding, simplex directions, perpendicular distances and sampling without replacement in NSGA selection.
- Bound and deduplicate swarm archives. Update grey wolves from three leaders even for small archives.
- Support callback-driven IMOPSO without Tk imports. Move final plots and metrics out of solve. Console output is opt-in.
- Correct benefit and cost directions in decision ranking and handle constant criteria and ties.

### Visualization and evaluation

- Add ParetoFrontPlot, FrontEvolutionPlot, ConvergencePlot and optimizer plotting shortcuts.
- Return Matplotlib figures, support paths with or without extensions and close managed figures.
- Add IGD and correct two-objective spread to account for the reference endpoints.

### Distribution and testing

- Package the library with PEP 517 and PEP 621 metadata and separate test and engineering extras.
- Add example smoke tests, seeded regression tests, metric and operator fixtures, plot export tests and a Python 3.8–3.14 CI matrix.
- Build and validate source and wheel distributions for tagged releases. Publish matching artifacts to GitHub Releases and PyPI through GitHub Actions.
