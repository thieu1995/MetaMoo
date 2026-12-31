# 📝 MetaMoo ChangeLog

[![Release](https://img.shields.io/github/v/release/thieu1995/MetaMoo?logo=github)](https://github.com/thieu1995/MetaMoo/releases)
[![PyPI](https://img.shields.io/pypi/v/metamoo?logo=pypi&logoColor=white)](https://pypi.org/project/metamoo/)
[![CI](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/MetaMoo/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/readthedocs/metamoo?logo=readthedocs&logoColor=white)](https://metamoo.readthedocs.io/en/latest/)

[1.0.0](#100--2026-12-30) · [0.3.0](#030--2026-12-30) · [0.2.0](#020--2026-12-29) · [0.1.0](#010--2026-12-29)

## 1.0.0 — 2026-12-30

[📦 PyPI](https://pypi.org/project/metamoo/1.0.0/) · [🚀 GitHub Release](https://github.com/thieu1995/MetaMoo/releases/tag/v1.0.0) · [📚 Documentation](https://metamoo.readthedocs.io/en/latest/) · [🔍 Changes since 0.3.0](https://github.com/thieu1995/MetaMoo/compare/v0.3.0...v1.0.0)

**MetaMoo 1.0.0** brings the full optimizer catalogue to the [README](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/README.md#optimizer-catalogue), adds software citation metadata and uses the MIT license. Install with `python -m pip install --upgrade metamoo==1.0.0`. Python 3.8 and later remain supported. Existing optimizer imports, `model.solve(problem)` and `model.best_front` still work.

### 📄 License and citation

- Release 1.0.0 under the [MIT license](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/LICENSE). Earlier release artifacts retain their original license files.
- Include [CITATION.cff](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/CITATION.cff) in the repository, source distribution and wheel. Add BibTeX and links to the code, guides, examples and releases on both landing pages.

### 🛠️ Numerical and plotting fixes

- On December 31, 2026, we refreshed the GitHub files for 1.0.0 to match the first PyPI upload. If you downloaded the December 30 wheel, reinstall with `python -m pip install --force-reinstall --no-deps metamoo==1.0.0` to get the corrected surface renderer.
- Draw complete quadrilaterals along the edges of a sampled `SurfacePlot` grid. This prevents a projection overflow seen with Matplotlib 3.11 on Python 3.14 when saving a figure. Contours still use the full grid.
- Use NumPy dot products for the affected matrix operations in reference association, angular selection, decomposition, covariance updates and surrogate training. This avoids spurious arithmetic warnings observed on Apple Silicon with Python 3.9 and 3.10. Check associations and distances against independently computed projections.
- Draw parallel coordinates on numeric axes with explicit tick labels. Repeated labels retain separate positions, and older Matplotlib versions can save annotated figures without converting arrays to scalars.
- On Python 3.9, use pyparsing before 3.3 for compatibility with the parser calls made by Matplotlib 3.9.

### 🧭 Choosing and using an optimizer

- Search all **232 import names** in the README, including the `DPPPS` alias for `TriP`. A generator keeps the table synchronized with the method guides.
- Explore all **231 optimizer classes** in the [catalogue](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/docs/methods/index.md). The [selection guide](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/docs/choosing.md) groups them by search mechanism, decision variables and problem requirements.
- Start with [NSGA-II and a print shop](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/examples/exam_nsga2.py). Reuse a single Pareto front to choose speed settings for different throughput targets and save an annotated plot.
- Follow the [modeling guide](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/docs/modeling.md) to define a custom `Problem`, decode named variables and evaluate batches. Learn how to [combine costs, rewards and constraints](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/docs/directions.md) and [choose a solution](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/docs/solutions.md).
- Use the [examples guide](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/examples/README.md) to find applications in resource allocation, shipping, location planning, lighting and feature selection.

### 🧪 Tests and maintenance

- Treat test warnings as errors. Run Linux jobs on Ubuntu 24.04 with Python 3.8–3.14 and add native macOS jobs for Python 3.9 and 3.10. Validate the software citation on CI.
- Run the Python examples in the README and user guides as standalone programs. Check that the catalogue covers every public optimizer, including compatibility names.
- Use shared server capacity and service allocation problems to test selection, archives, decomposition and evaluation counts.
- Test decisions in their original units, including delivery days saved, integer parcel counts and a throughput target that no printer setting can meet.
- Keep historical studies in a [separate archive](https://github.com/thieu1995/MetaMoo/blob/v1.0.0/benchmarks/README.md) outside the user guide, installation and standard test workflow.

## 0.3.0 — 2026-12-30

[📦 PyPI](https://pypi.org/project/metamoo/0.3.0/) · [🚀 GitHub Release](https://github.com/thieu1995/MetaMoo/releases/tag/v0.3.0) · [🔍 Compare with 0.2.0](https://github.com/thieu1995/MetaMoo/compare/v0.2.0...v0.3.0) · [📚 Catalogue](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/index.md) · [💻 Examples](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/examples/README.md)

**MetaMoo 0.3.0 exposes 231 distinct optimizer classes** through a common `solve(problem)` interface. The [method guides](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/index.md) cover 220 of these classes in 221 entries. Each entry links an annotated example, focused tests and the original publication. [DP-PPS](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/dppps.md) and [TriP](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/trip.md) in that collection use the same procedure and publication. `DPPPS` is a compatibility alias for `TriP`.

### 🧩 Algorithm families

| Area | Additions and behavior |
| --- | --- |
| Decomposition | [MOEA/D](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/moead.md) supports five aggregation rules. AWA, AdaW and URAW adapt weights. DRA allocates evaluations by utility. STM uses stable matching. FRRMAB, DYTS and DQN choose variation operators from recent experience. |
| Many objectives | [RVEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/rvea.md) and RVEAa select by angle and distance. ThetaDEA, VaEA, GrEA, BiGE, SRA, S-CDAS and TS-NSGA-II use different combinations of angular, grid and rank information. |
| Geometry and approximation | [AGE-II](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/ageii.md) maintains approximation targets on an epsilon grid. [AGE-MOEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/agemoea.md) fits a diagonal point. [AGE-MOEA-II](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/age2.md) uses Newton iteration and a projected midpoint for arc lengths. |
| Preference and robustness | GNSGA2 and RNSGA2 accept aspiration points in user units. [ISIBEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/isibea.md) accepts a choice callback. NSGA2DTI estimates local mean performance and keeps nominal solutions separately. |
| Swarms | [GridMOPSO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/gridmopso.md) samples sparsely populated boxes. MOPSOCD and SMPSO control crowding and motion. RingPSOSCD preserves multiple decisions at equal cost. CMOPSO, LMOCSO and SECSO use competition. |
| Constraints | [CCMO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/ccmo.md), BiCo, CMOCSO and CTAEA share information across populations or archives. PPS and DCNSGA3 vary constraint handling through the run. |
| Indicators and archives | IBEA, HypE, SIBEA and SMS-EMOA expose different indicator selection policies. [TwoArch2](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/twoarch2.md) separates convergence and diversity. PESA2, EpsilonMOEA, MPAES and MOCell offer region or neighborhood selection. |
| Sparse problems | [SparseEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/sparseea.md) probes individual coordinates and evolves activity masks. SparseEA2 links mask mutation to grouped real variables. SNSGA2 varies the fraction of nonzero coordinates. |
| Expensive evaluations | [ParEGO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/parego.md), EIMEGO, MultiObjectiveEGO and SMSEGO select true evaluations through surrogate acquisition functions. KRVEA, PBRVEA and PBNSGA3 support batches. ADSAPSO fits only selected variables. |

### 🔬 Choosing a search strategy

- **Expensive models** · [MOEADEGO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/moeadego.md) fits local Gaussian processes near cluster centers. [ABSAEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/absaea.md) schedules angle penalties. [EDNARMOEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/ednarmoea.md) samples a dropout network to estimate uncertainty. All three distinguish model predictions from real evaluations.
- **Reference sets and IGD** · [ARMOEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/armoea.md) adapts rays. [MOEAIGDNS](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/moeaigdns.md) uses archived points directly. [MaOEAIGD](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/maoeaigd.md) estimates extremes before solving a minimum-cost assignment. Its preliminary generations contribute to the evaluation counter.
- **Geometry** · MaOEACSS and MaOEADDFC combine convergence with angular or directional crowding. MaOEAIT searches a learned decision subspace. MaOEARD locates target points before restarting. [KnEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/knea.md) identifies knees within each front. PeEA estimates curvature and PREA filters a promising region.
- **Spacing and decomposition** · RSEA projects objectives onto a planar grid. RPEA shifts references along individual axes. MOEAPC relocates solutions between polar cells. MSEA changes its steady-state rule as spacing improves. [MSOPS2](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/msops2.md) generates targets automatically, while [MOMBI2](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/mombi2.md) adapts R2 normalization using recent nadir variance.
- **Preferences, constraints and disturbances** · PICEAg coevolves aspiration vectors. TiGE2 balances performance and violation. [CDPEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/cdpea.md) shares offspring across two populations. MOEARE records repeated disturbances. CNSDEDVC classifies variables by their sensitivity before allocating differential evolution trials.

### 🧰 Specialized problem types

- **Changing environments** · [DNSGA2](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/dnsga2.md) supports random and mutated immigrants. [SGEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/sgea.md) predicts a shift from the archive centroid. Both report detection epochs and preserve prior populations separately. Read the [NSGA-II naming guide](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/README.md#similar-names-in-the-nsga-ii-family) before choosing a variant.
- **Equivalent decisions** · [CMMO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/cmmo.md), CoMMEA, HREA, MMEAWI and DNNSGA2 include placement examples. Inspect the decision vectors to see separate regions that overlap on an objective plot. HREA also exposes a hierarchy of local fronts.
- **Large search spaces** · [LCSA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/lcsa.md) explores linear combinations. [WOF](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/wof.md) optimizes weights for groups of variables. LSMOF optimizes the lengths of rays. Their examples use small inner budgets and count evaluations on the original problem.
- **Sparsity and feature selection** · MPMMEA splits and merges mask populations. PMMOEA mines containment patterns. MSKEA combines probes with cumulative elite votes. [DAEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/daea.md) balances feature counts and validation error using a fixed train and validation split.
- **Selection** · CAEAD alternates relaxed and tightening phases. CMME combines constraint handling with theta ranking. CAMOEA clusters front points. LMPFE fits local surfaces. EFRRR restricts scalar competitions and DMOEAeC rotates the primary objective.

### 🧮 Local search, models and shared decisions

- **Differentiable problems** · [FRCGM](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/frcgm.md) runs parallel scalarizations. Izui infers weights and MOSD searches for a common descent direction. MOEGS estimates directions by sampling. MOCGDE treats aligned and conflicting coordinates separately.
- **Local improvement and variation** · [MTS](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/mts.md) grades three searches per trajectory. NSLS uses two-sided steps. CCGDE3, MyODEMR and EMyOC offer differential search with different selection policies. CPSMOEA classifies several trials before evaluating one per parent.
- **Decision and objective geometry** · DWU weights decision distances by dominance. RMMEDA learns local principal subspaces. [GFMMOEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/gfmmoea.md) fits a power surface, HEA measures hyper-dominance and HpaEA estimates local hyperplanes. WVMOEAP supports multiple preference regions.
- **Evaluation budgets** · [SMOA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/smoa.md) predicts a batch and ISMOA updates after each observation. EMMOEA models expected improvement of an indicator. RGAM12 and RGAM22 distinguish individual constraint models from one aggregate response.
- **Large designs** · DGEA separates directional offspring generation from survivor selection. FLEA samples directions in two kinds of neighborhoods. [FDV](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/fdv.md) supports five base optimizers and gradually restores full precision.
- **Multitasking** · [MOMFEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/momfea.md) uses a fixed transfer rate. MOMFEAII estimates one per pair. Both return separate fronts and count evaluations across tasks. C3M handles constraints in stages. MTCMO and IMTCMO use a dynamic auxiliary population for one constrained problem.

### 🛠️ Constrained and bilevel optimization

- [TriP](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/trip.md) pairs push–pull decomposition with two genetic populations. [C-TSEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/ctsea.md) carries feasible backups from the reference-guided stage into constrained selection. [URCMO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/urcmo.md) chooses transfer operators from the relationship between the constrained and unconstrained fronts.
- MCCMO merges cooperating populations. CMOEMT transfers between three constraint treatments. ICMA uses a ratio indicator and a mating archive. [CMOQLMT](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/cmoqlmt.md) learns which auxiliary task has contributed successful offspring.
- MSCMO introduces constraints according to feasibility rates. MSCEA maintains separate constraint boundaries. TPCMaO transfers feasible solutions while relaxing a third population. CMEGL combines global and local helpers.
- [ToP](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/top.md) starts with scalar search. TSTI combines proximity, crowding and violation before strength selection. DSPCMDE blends constrained and unconstrained ranks on a cosine schedule.
- [NBLEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/nblea.md) evaluates leader decisions through a nested follower search. [BLEAQ-II](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/bleaqii.md) approximates the follower response and optimal value. Both examples show how to specify each level.

### 🧬 Representations, variation and learned geometry

- [MO-CMA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/mocma.md) adapts a distribution per survivor, MOEA-D-CMA adapts selected subproblems and S3-CMA-ES operates on interacting groups. [GLMO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/glmo.md) shares one mutation quantile across a group of variables in NSGA-II, NSGA-III or SMPSO.
- [LMEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/lmea.md), MOEA-DVA and RMOEA-DVA estimate how individual variables affect convergence and diversity. SSCEA uses two archives. LMOEA-DS probes both bounds. LERD evolves a second population of variable partitions.
- [TriMOEA-TA&R](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/trimoeatar.md) recombines locally converged decisions with a diverse archive. IM-MOEA learns inverse Gaussian processes and IM-MOEA-D routes trials to decomposition neighborhoods.
- SMEA and CMOSMA learn neighborhoods with self-organizing maps. DEA-GNG and RVEA-iGNG adapt directions through growing neural gas. [CLIA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/clia.md) combines cascade clustering with an incremental classifier for active directions.
- [SLMEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/slmea.md) clusters mask activation patterns. [HHC-MMEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/hhcmmea.md) splits and merges sparse groups. [SGECF](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/sgecf.md) learns a target support size from elites. [MOEA-PSL](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/moeapsl.md) learns latent representations of both masks and real variables.

### 🧠 Prediction and expensive evaluations

- [OSP-NSDE](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/ospnsde.md) predicts objective targets from earlier fronts and follows them with a bounded local search. The counter includes the local objective calls.
- [CSEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/csea.md) learns quality labels from reference points. MCEA-D trains a neighborhood classifier per direction. [PC-SAEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/pcsaea.md) compares ordered pairs. [REMO](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/remo.md) learns better, equivalent and worse relations.
- [HeE-MOEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/heemoea.md) combines nine model and feature combinations. ESBCEO uses local Kriging models and decision entropy. MO-L2SMEA projects observations onto lines and learns scalar surrogates.
- [KTA2](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/kta2.md) weighs convergence, diversity and uncertainty. [KTS](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/kts.md) switches between objective and constraint searches. [MGSAEA](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/docs/methods/mgsaea.md) adjusts how many constraint responses are modeled as feasibility changes.

### 🚀 Upgrade

- Install with `python -m pip install --upgrade metamoo==0.3.0` on Python 3.8 or newer. Existing callers can keep using `model.solve(problem)` and `model.best_front`.
- If a study depends on an exact search trajectory, keep the original environment and package version. Changes to mating, feasibility handling, normalization and truncation affect the sequence of candidates.

### ⚙️ Problem definition and evaluation accounting

- Pass `constraints` or `constraints_batch` for inequalities expressed as signed residuals. A value at or below zero satisfies a constraint. Inspect `agent.violations`, `agent.cv` and `agent.feasible` before selecting a solution. The [NSGA-II example](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/examples/algorithms/exam_nsga2.py) combines constraints with a maximized objective.
- Retrieve population-level residuals with `get_constraints()` and totals with `get_cv()`. Constraint-aware selectors prioritize feasible candidates. Check each method’s page for its treatment of infeasible designs.
- Inspect `nfe_counter` to track calls to your objective. Initial designs, single-variable probes, local trials and infill evaluations all count. Surrogate predictions do not increase the counter.

### 🐛 Selection and numerical fixes

- Carry splitting-front crowding scores into NSGA-II mating. NSGA-III tracks the feasible ideal, uses feasibility tournaments for constrained problems and protects intercept fitting against degenerate fronts.
- Update GDE3 trial acceptance, violation-space ranking and iterative crowding truncation. Preserve the distinction between raw objectives and minimization costs across mixed-direction runs.
- Handle zero-width grids, tied columns, singular intercept fits and tiny projected vectors. Test the boundary and interior formulas of distance-based selection separately.
- Check enhanced IGD contributions against explicit leave-one-out calculations. Use the corrected nearest and second-nearest costs in both ARMOEA selection phases. Keep one contribution per newly active solution even when it covers multiple targets.
- Compute MSOPS2 angular scores in log space and compare each valid solution with a different valid competitor. Handle unmet PICEAg goals and inactive TiGE2 constraints without division by zero.
- Keep the original `MOPSO` class available. Choose `GridMOPSO` explicitly to enable the adaptive grid repository. Keep `AGEMOEA2` for the geometry-based solver and use `AGEII` for the approximation algorithm.
- Use enhanced IGD contributions in C-TSEA mating. Normalize objectives with guarded ranges and remove zero differences before the KTA2 signed-rank test. Keep prediction means and uncertainties in separate arrays when selecting MO-L2SMEA candidates.

### 🧪 Tests and reproducibility

- Measure coverage against the same checkout that runs the tests. Validate the built wheel separately in an isolated Python process. GitHub Release notes now show the section for the tagged version.
- Run each catalogue example from a fresh configuration and replay it on the same solver. Compare evaluation counts, decisions, raw objectives and the returned front within numerical tolerances.
- Run the [README](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/README.md) Python snippets from isolated directories and verify the chart files. Compare the source of each catalogue example with the corresponding documentation block.
- Reuse a nonnegative seed and pin the numerical environment to replay a run. Changes to selection, mating and normalization can alter the stochastic trajectory compared with 0.2.0.

### 📚 Documentation

- Link each catalogue entry to its primary publication, source, example and tests. The review notes identify decisions in the Python implementation, differences from the 2023 MATLAB snapshot and limitations of the source comparison.
- Add a [guide to examples](https://github.com/thieu1995/MetaMoo/blob/v0.3.0/examples/README.md) covering custom problems, mixed directions, reference directions, expensive evaluations and charts. Each method script explains the problem, its specific settings and how to read the result.

## 0.2.0 — 2026-12-29

[📦 PyPI](https://pypi.org/project/metamoo/0.2.0/) · [🚀 Release](https://github.com/thieu1995/MetaMoo/releases/tag/v0.2.0) · [🔍 Compare changes](https://github.com/thieu1995/MetaMoo/compare/v0.1.0...v0.2.0)

### 🧩 Algorithms and problem modeling

- Add mixed minimization and maximization via `Problem(directions=...)`. Agent objectives and plots retain natural values. Use `Agent.costs` or `Population.get_costs()` for minimization coordinates.
- Add AGE-MOEA-II, SPEA2+, Balanced NSGA-II, Truthful NSGA-II, current crowding NSGA-II and Dynamic NSGA-II with evaluation-based growth.
- Add NSDE, GDE3 and NSDE-R for differential evolution with crowding, pairwise competition or reference-direction survival.

### ⚙️ Batch evaluation and Pareto sorting

- Add optional `Problem(objectives_batch=...)` for (candidates, variables) matrices and validate finite, consistent objective rows. The counter still counts individual solutions. MOEA/D keeps its immediate replacement schedule.
- Sort two-objective fronts with a stable O(n log n) sweep. For higher dimensions, stop ranking survivor pools after the splitting front. Preserve tied objective vectors.
- Vectorize donor sampling, binomial crossover and GDE3 competition. Reuse MOEA/D neighborhood costs and SPEA2 archive distances. Use round-based reference niching.
- Guard AGE-MOEA-II against nearly singular intercepts during normalization.

### ⚙️ Defaults and compatibility

- Use bounded SBX and polynomial mutation on continuous generational genetic searches. Retain the previous operator pair for MOEA/D and non-continuous problems. Explicit operator choices still take precedence.
- Add rank and crowding tournaments for NSGA-II and rank tournaments for NSGA-III. A fixed seed reproduces a run within the same configuration and environment. Trajectories can change across versions.
- Accept explicit `ref_dirs` in NSGA3 and NSDER. Automatic lattice resolution now limits the number of default directions for high objective counts. Set `n_divisions=10` to request the old resolution.

### 🧪 Optimizer tests

- Extend automated checks for geometry, tied objectives, duplicate vectors, phase boundaries, differential donors and equivalence to explicitly negated objectives.

## 0.1.0 — 2026-12-29

[📦 PyPI](https://pypi.org/project/metamoo/0.1.0/) · [🚀 Release](https://github.com/thieu1995/MetaMoo/releases/tag/v0.1.0)

First packaged release of MetaMoo for Python 3.8 and newer.

### 🧩 Algorithms

- Include the NSGA1, NSGA2, NSGA3, MOPSO, MOGWO and IMOPSO implementations from the research code.
- Add SPEA2 with dominance strength, nearest-neighbor density, binary tournaments and lexicographic archive truncation.
- Add MOEA/D with neighborhood mating, ideal-point updates and weighted Tchebycheff replacement.
- Include small example problems with two, three or more objectives and an optional speed reducer model.

### 🔧 Reliability and API changes

- Reset the optimizer, variable and operator random streams on each solve. Accept a per-call seed, including zero.
- Validate finite objective vectors and their length at evaluation. Lambdas, callable objects and NumPy arrays work without inspecting Python source.
- Count initial evaluations, reset counters on reuse and expose `best_front` and optional objective history.
- Share variation across genetic optimizers and velocity updates across swarm variants. Provide default crossover and mutation.
- Copy skipped crossover parents, fix multi-point slicing, order mutation cuts and respect the requested Gaussian repair scale.
- Use per-front crowding, simplex directions, perpendicular distances and sampling without replacement in NSGA selection.
- Bound and deduplicate swarm archives. Update grey wolves from three leaders even for small archives.
- Support callback-driven IMOPSO without Tk imports. Move final plots and metrics out of solve. Console output is opt-in.
- Correct benefit and cost directions in decision ranking and handle constant criteria and ties.

### 📈 Visualization and evaluation

- Add ParetoFrontPlot, FrontEvolutionPlot, ConvergencePlot and optimizer plotting shortcuts.
- Return Matplotlib figures, support paths with or without extensions and close managed figures.
- Add IGD and correct two-objective spread to account for the reference endpoints.

### 📦 Distribution and testing

- Package the library with PEP 517 and PEP 621 metadata and separate test and engineering extras.
- Add example smoke tests, seeded regression tests, metric and operator fixtures, plot export tests and a Python 3.8–3.14 CI matrix.
- Build and validate source and wheel distributions for tagged releases. Publish matching artifacts to GitHub Releases and PyPI through GitHub Actions.
