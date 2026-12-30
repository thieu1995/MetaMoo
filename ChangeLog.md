# ChangeLog

[Development](#030dev0) · [0.2.0](#020--2026-12-29) · [0.1.0](#010--2026-12-29)

## 0.3.0.dev0

**🚧 In development on [dev/0.3.0](https://github.com/thieu1995/MetaMoo/tree/dev/0.3.0)** · [Method catalogue](docs/methods/index.md) · [Runnable examples](examples/README.md)

### 🧩 Algorithm families

| Area | Additions and behavior |
| --- | --- |
| Decomposition | [MOEA/D](docs/methods/moead.md) supports five aggregation rules. AWA, AdaW and URAW adapt weights. DRA allocates evaluations by utility. STM uses stable matching. FRRMAB, DYTS and DQN choose variation operators from recent experience. |
| Many objectives | [RVEA](docs/methods/rvea.md) and RVEAa select by angle and distance. ThetaDEA, VaEA, GrEA, BiGE, SRA, S-CDAS and TS-NSGA-II use different combinations of angular, grid and rank information. |
| Geometry and approximation | [AGE-II](docs/methods/ageii.md) maintains approximation targets on an epsilon grid. [AGE-MOEA](docs/methods/agemoea.md) fits a diagonal point. [AGE-MOEA-II](docs/methods/age2.md) uses Newton iteration and a projected midpoint for arc lengths. |
| Preference and robustness | GNSGA2 and RNSGA2 accept aspiration points in user units. [ISIBEA](docs/methods/isibea.md) accepts a choice callback. NSGA2DTI estimates local mean performance and keeps nominal solutions separately. |
| Swarms | [GridMOPSO](docs/methods/gridmopso.md) samples sparsely populated boxes. MOPSOCD and SMPSO control crowding and motion. RingPSOSCD preserves multiple decisions at equal cost. CMOPSO, LMOCSO and SECSO use competition. |
| Constraints | [CCMO](docs/methods/ccmo.md), BiCo, CMOCSO and CTAEA share information across populations or archives. PPS and DCNSGA3 vary constraint handling through the run. |
| Indicators and archives | IBEA, HypE, SIBEA and SMS-EMOA expose different indicator selection policies. [TwoArch2](docs/methods/twoarch2.md) separates convergence and diversity. PESA2, EpsilonMOEA, MPAES and MOCell offer region or neighborhood selection. |
| Sparse problems | [SparseEA](docs/methods/sparseea.md) probes individual coordinates and evolves activity masks. SparseEA2 links mask mutation to grouped real variables. SNSGA2 varies the fraction of nonzero coordinates. |
| Expensive evaluations | [ParEGO](docs/methods/parego.md), EIMEGO, MultiObjectiveEGO and SMSEGO select true evaluations through surrogate acquisition functions. KRVEA, PBRVEA and PBNSGA3 support batches. ADSAPSO fits only selected variables. |

### 🔬 Choosing a search strategy

- **Expensive models** · [MOEADEGO](docs/methods/moeadego.md) fits local Gaussian processes near cluster centers. [ABSAEA](docs/methods/absaea.md) schedules angle penalties. [EDNARMOEA](docs/methods/ednarmoea.md) samples a dropout network to estimate uncertainty. All three distinguish model predictions from real evaluations.
- **Reference sets and IGD** · [ARMOEA](docs/methods/armoea.md) adapts rays. [MOEAIGDNS](docs/methods/moeaigdns.md) uses archived points directly. [MaOEAIGD](docs/methods/maoeaigd.md) estimates extremes before solving a minimum-cost assignment. Its preliminary generations contribute to the evaluation counter.
- **Geometry** · MaOEACSS and MaOEADDFC combine convergence with angular or directional crowding. MaOEAIT searches a learned decision subspace. MaOEARD locates target points before restarting. [KnEA](docs/methods/knea.md) identifies knees within each front. PeEA estimates curvature and PREA filters a promising region.
- **Spacing and decomposition** · RSEA projects objectives onto a planar grid. RPEA shifts references along individual axes. MOEAPC relocates solutions between polar cells. MSEA changes its steady-state rule as spacing improves. [MSOPS2](docs/methods/msops2.md) generates targets automatically, while [MOMBI2](docs/methods/mombi2.md) adapts R2 normalization using recent nadir variance.
- **Preferences, constraints and disturbances** · PICEAg coevolves aspiration vectors. TiGE2 balances performance and violation. [CDPEA](docs/methods/cdpea.md) shares offspring across two populations. MOEARE records repeated disturbances. CNSDEDVC classifies variables by their sensitivity before allocating differential evolution trials.

### 🧰 Specialized problem types

- **Changing environments** · [DNSGA2](docs/methods/dnsga2.md) supports random and mutated immigrants. [SGEA](docs/methods/sgea.md) predicts a shift from the archive centroid. Both report detection epochs and preserve prior populations separately. Read the [NSGA-II naming guide](docs/README.md#similar-names-in-the-nsga-ii-family) before choosing a variant.
- **Equivalent decisions** · [CMMO](docs/methods/cmmo.md), CoMMEA, HREA, MMEAWI and DNNSGA2 include placement examples. Inspect the decision vectors to see separate regions that overlap on an objective plot. HREA also exposes a hierarchy of local fronts.
- **Large search spaces** · [LCSA](docs/methods/lcsa.md) explores linear combinations. [WOF](docs/methods/wof.md) optimizes weights for groups of variables. LSMOF optimizes the lengths of rays. Their examples use small inner budgets and count evaluations on the original problem.
- **Sparsity and feature selection** · MPMMEA splits and merges mask populations. PMMOEA mines containment patterns. MSKEA combines probes with cumulative elite votes. [DAEA](docs/methods/daea.md) balances feature counts and validation error using a fixed train and validation split.
- **Selection** · CAEAD alternates relaxed and tightening phases. CMME combines constraint handling with theta ranking. CAMOEA clusters front points. LMPFE fits local surfaces. EFRRR restricts scalar competitions and DMOEAeC rotates the primary objective.

### 🧮 Local search, models and shared decisions

- **Differentiable problems** · [FRCGM](docs/methods/frcgm.md) runs parallel scalarizations. Izui infers weights and MOSD searches for a common descent direction. MOEGS estimates directions by sampling. MOCGDE treats aligned and conflicting coordinates separately.
- **Local improvement and variation** · [MTS](docs/methods/mts.md) grades three searches per trajectory. NSLS uses two-sided steps. CCGDE3, MyODEMR and EMyOC offer differential search with different selection policies. CPSMOEA classifies several trials before evaluating one per parent.
- **Decision and objective geometry** · DWU weights decision distances by dominance. RMMEDA learns local principal subspaces. [GFMMOEA](docs/methods/gfmmoea.md) fits a power surface, HEA measures hyper-dominance and HpaEA estimates local hyperplanes. WVMOEAP supports multiple preference regions.
- **Evaluation budgets** · [SMOA](docs/methods/smoa.md) predicts a batch and ISMOA updates after each observation. EMMOEA models expected improvement of an indicator. RGAM12 and RGAM22 distinguish individual constraint models from one aggregate response.
- **Large designs** · DGEA separates directional offspring generation from survivor selection. FLEA samples directions in two kinds of neighborhoods. [FDV](docs/methods/fdv.md) supports five base optimizers and gradually restores full precision.
- **Multitasking** · [MOMFEA](docs/methods/momfea.md) uses a fixed transfer rate. MOMFEAII estimates one per pair. Both return separate fronts and count evaluations across tasks. C3M handles constraints in stages. MTCMO and IMTCMO use a dynamic auxiliary population for one constrained problem.

### ⚙️ Problem definition and evaluation accounting

- Pass `constraints` or `constraints_batch` for inequalities expressed as signed residuals. A value at or below zero satisfies a constraint. Inspect `agent.violations`, `agent.cv` and `agent.feasible` before selecting a solution. The [NSGA-II example](examples/algorithms/exam_nsga2.py) combines constraints with a maximized objective.
- Retrieve population-level residuals with `get_constraints()` and totals with `get_cv()`. Constraint-aware selectors prioritize feasible candidates. Check each method’s page for its treatment of infeasible designs.
- Use `nfe_counter` when comparing search budgets. Initial designs, single-variable probes, local trials and infill evaluations can make equally long runs cost different amounts. Model predictions do not count as expensive evaluations.

### 🐛 Selection and numerical fixes

- Carry splitting-front crowding scores into NSGA-II mating. NSGA-III tracks the feasible ideal, uses feasibility tournaments for constrained problems and protects intercept fitting against degenerate fronts.
- Update GDE3 trial acceptance, violation-space ranking and iterative crowding truncation. Preserve the distinction between raw objectives and minimization costs across mixed-direction runs.
- Handle zero-width grids, tied columns, singular intercept fits and tiny projected vectors. Test the boundary and interior formulas of distance-based selection separately.
- Check enhanced IGD contributions against explicit leave-one-out calculations. Use the corrected nearest and second-nearest costs in both ARMOEA selection phases. Keep one contribution per newly active solution even when it covers multiple targets.
- Compute MSOPS2 angular scores in log space and compare each valid solution with a different valid competitor. Handle unmet PICEAg goals and inactive TiGE2 constraints without division by zero.
- Keep the original `MOPSO` class available. Choose `GridMOPSO` explicitly to enable the adaptive grid repository. Keep `AGEMOEA2` for the geometry-based solver and use `AGEII` for the approximation algorithm.

### 🧪 Tests and reproducibility

- Run each catalogue example from a fresh configuration and replay it on the same solver. Compare evaluation counts, decisions, raw objectives and the returned front within numerical tolerances.
- Run the [README](README.md) Python snippets from isolated directories and verify the chart files. Compare the source of each catalogue example with the corresponding documentation block.
- Reuse a nonnegative seed and pin the numerical environment to replay a run. Changes to selection, mating and normalization can alter the stochastic trajectory compared with 0.2.0.

### 📚 Documentation

- Link each catalogue entry to its primary publication, source, example and tests. The review notes identify decisions in the Python implementation, differences from the 2023 MATLAB snapshot and limitations of the source comparison.
- Add a [guide to examples](examples/README.md) covering custom problems, mixed directions, seed sweeps, reference directions, expensive evaluations and charts. Each method script explains the problem, its specific settings and how to read the result.
- Preserve the [30-seed benchmark report](docs/results.md) as a record of the 0.2.0 experiments. Its results apply to the solvers and configurations measured there.

## 0.2.0 — 2026-12-29

### 📊 Evaluation and performance

- Add optional `Problem(objectives_batch=...)` for (candidates, variables) matrices and validate finite, consistent objective rows. The counter still counts individual solutions. MOEA/D keeps its immediate replacement schedule.
- Sort two-objective fronts with a stable O(n log n) sweep. For higher dimensions, stop ranking survivor pools after the splitting front. Preserve tied objective vectors.
- Vectorize donor sampling, binomial crossover and GDE3 competition. Reuse MOEA/D neighborhood costs and SPEA2 archive distances. Use round-based reference niching.
- Guard AGE-MOEA-II against nearly singular intercepts found during DTLZ4 benchmarking.

### ⚙️ Defaults and compatibility

- Use bounded SBX and polynomial mutation on continuous generational genetic searches. Retain the previous operator pair for MOEA/D and non-continuous problems. Explicit operator choices still take precedence.
- Add rank and crowding tournaments for NSGA-II and rank tournaments for NSGA-III. A fixed seed reproduces a run within the same configuration and environment. Trajectories can change across versions.
- Accept explicit `ref_dirs` in NSGA3 and NSDER. Automatic lattice resolution now limits the number of default directions for high objective counts. Set `n_divisions=10` to request the old resolution.

### 🧩 Algorithms and problem modeling

- Add mixed minimization and maximization via `Problem(directions=...)`. Agent objectives and plots retain natural values. Use `Agent.costs` or `Population.get_costs()` for minimization coordinates.
- Add AGE-MOEA-II, SPEA2+, Balanced NSGA-II, Truthful NSGA-II, current crowding NSGA-II and Dynamic NSGA-II with evaluation-based growth.
- Add NSDE, GDE3 and NSDE-R for differential evolution with crowding, pairwise competition or reference-direction survival.

### 🧪 Validation and benchmarks

- Publish 30-seed ZDT and DTLZ comparisons against pymoo, with raw measurements, reference sets, archived fronts and scripts for pfevaluator replay. Benchmark dependencies stay outside the library.
- Add 17,700 measured runs for the 0.2.0 comparison, including DTLZ1–4 at 5, 8, 10 and 15 objectives. Report exact paired Wilcoxon tests with Holm correction and separate Monte Carlo HV estimates from exact HV. [Read the full report](https://metamoo.readthedocs.io/en/latest/results/).
- Extend automated checks for geometry, tied objectives, duplicate vectors, phase boundaries, differential donors and equivalence to explicitly negated objectives.

## 0.1.0 — 2026-12-29

First packaged release of MetaMoo for Python 3.8 and newer.

### 🧩 Algorithms

- Include the NSGA1, NSGA2, NSGA3, MOPSO, MOGWO and IMOPSO implementations from the research code.
- Add SPEA2 with dominance strength, nearest-neighbor density, binary tournaments and lexicographic archive truncation.
- Add MOEA/D with neighborhood mating, ideal-point updates and weighted Tchebycheff replacement.
- Add configurable DTLZ2 alongside ZDT1, ZDT2, a three-objective example and the optional speed reducer problem.

### 🔧 Reliability and API changes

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
