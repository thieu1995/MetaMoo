# Archived 0.1.0 and preview benchmarks

See the [0.2.0 results](results.md) for updated comparisons, many-objective runs and paired tests.

**The evaluation budget changed which library produced the better front.** At 3,600 evaluations, MetaMoo 0.1.0 had higher median hypervolume (HV) in 28 of 65 comparisons. At 10,800, this fell to 18. At the larger budget pymoo had lower inverted generational distance (IGD) in 49 comparisons. Results describe these implementations and settings on one machine.

| Evaluations per run | Metric | MetaMoo better | Equal | pymoo better |
|---:|---|---:|---:|---:|
| 3,600 | HV ↑ | 28 | 19 | 18 |
| 3,600 | IGD ↓ | 31 | 0 | 34 |
| 3,600 | Wall time ↓ | 24 | 0 | 41 |
| 10,800 | HV ↑ | 18 | 12 | 35 |
| 10,800 | IGD ↓ | 16 | 0 | 49 |
| 10,800 | Wall time ↓ | 25 | 0 | 40 |

One comparison is one algorithm pair on one problem. We compare the medians of 30 runs with an absolute tie tolerance of 1e-12. These are descriptive counts. Small numerical wins may be within seed-to-seed variability. The two budgets reuse the same seed IDs and should be interpreted separately.

![Better medians at 10,800 evaluations by problem and algorithm](data/outcomes.png)

## Where the difference matters

- **ZDT1, NSGA-II.** At 3,600 evaluations median HV was 0.7752 for MetaMoo and 0.6834 for pymoo. Both improved by 10,800 evaluations, reaching 0.8345 and 0.8555 respectively. Median IGD then favored pymoo, 0.00052 against 0.00128.
- **DTLZ3.** At 10,800 evaluations all five pairs had zero median HV on both sides. The approximation must enter the reference box to contribute volume. IGD still distinguished the runs. For NSGA-III, median IGD was 1.204 for MetaMoo and 0.258 for pymoo.
- **DTLZ6.** MetaMoo had lower median IGD in all five pairs at the larger budget. Gaussian replacement followed by clipping can reach exact lower bounds. This may help on this problem, but isolating that effect requires an operator-controlled experiment.
- **MOEA/D.** MetaMoo used less wall time on all 13 problems at both budgets. At 10,800 evaluations its median time ratio across problems was 0.24, with six HV wins, one tie and six losses. On ZDT1 it took 0.387 s versus 1.847 s while reaching lower HV (0.775 versus 0.849).
- **SPEA2.** MetaMoo took longer on every problem at both budgets. Its median time ratio was 2.66 at the larger budget. Archive truncation and per-candidate evaluation are useful targets for profiling.

### Full results

- [0.1.0 at 3,600 evaluations](short.md) and [0.1.0 at 10,800 evaluations](long.md) cover five pairs including the MOPSO family comparison.
- [Development results at 3,600 evaluations](preview.md) cover nine additional variants. AGE-MOEA-II had lower median IGD on eight problems. All three differential evolution implementations took longer than their pymoo counterparts on all 13 problems.
- [Per-run CSV](data/runs.csv) and [summary CSV](data/summary.csv) include mean, sample standard deviation, median, quartiles and counts of zero HV in the summary. [Archived objective vectors](https://github.com/thieu1995/MetaMoo/blob/main/benchmarks/fronts.npz) allow the quality scores to be recalculated.

## Experimental design

We ran 14,820 timed optimizations with 81,432,000 total objective evaluations, excluding warmups. Each problem, algorithm and budget used seed IDs 0–29 on both sides. Matching seed IDs do not imply identical initial populations or random streams. A deterministic shuffle distributes pairs across workers. Each pair runs sequentially in the same process, with the first library alternating by seed parity.

The fixed population size was 36. Counts include the initial population and 99 or 299 offspring generations. Both libraries' actual evaluation counters were checked after every run. We took unique non-dominated objective vectors from each final population. For both swarm methods we used the external archive. MetaMoo MOEA/D also maintains an archive, but we used its final population for parity with pymoo. The reference front was never used for optimization.

### Problems and reference samples

The harness imports existing problems. Both solvers use the same backend for a given problem. MetaMoo evaluates single candidates and pymoo can submit batches.

| Problems | Decision variables | Objectives | Source and reference |
|---|---:|---:|---|
| ZDT1, ZDT2, ZDT3 | 30 | 2 | opfunu, 1,000 front samples each |
| ZDT4, ZDT6 | 10 | 2 | opfunu, 1,000 samples each |
| ZDT5 | 80 | 2 | pymoo normalized variant, 31 discrete reference points |
| DTLZ1 | 7 | 3 | pymoo, 990 simplex directions |
| DTLZ2 | 12 | 3 | opfunu, 1,000 samples |
| DTLZ3, DTLZ4 | 12 | 3 | pymoo, 990 projected simplex directions |
| DTLZ5, DTLZ6 | 12 | 3 | pymoo, 1,000 sampled rows each |
| DTLZ7 | 22 | 3 | pymoo, 1,000 sampled rows |

[opfunu 1.2.0](https://pypi.org/project/opfunu/1.2.0/) supplies the five continuous ZDT problems and DTLZ2. The remaining cases use [pymoo 0.6.2.1](https://pypi.org/project/pymoo/0.6.2.1/). ZDT5 is a **threshold encoding** experiment. Both libraries optimize continuous vectors and evaluate each component as a bit at or above 0.5. A native binary algorithm may perform differently. DTLZ5–7 use a fixed sample without replacement from pymoo's front files, with NumPy seed 0. This study covers two and three objectives only.

### Measuring quality

All objectives are minimized. We subtract the per-column minima of the reference sample and divide by its per-column ranges. We transform all approximations with the same constants for the problem. We use [pfevaluator 1.2.0](https://pypi.org/project/pfevaluator/1.2.0/) for every score.

- **HV** uses exact dominated volume with a fixed upper corner of 1.1 in each normalized coordinate. We cap coordinates at that corner only for HV so boxes outside it have zero volume. HV can exceed one.
- **IGD** is pfevaluator's `IGD` convention. For nearest Euclidean distances from the reference points to the approximation, it divides the square root of the sum of squared distances by the reference sample size. The CSV also includes `igd_mean`, the arithmetic mean of distances used by MetaMoo's convergence plot. IGD uses all front points without clipping. Compare scores within each problem, as the reference sample and its size affect the scale.

### What is matched?

| MetaMoo | pymoo | Interpretation |
|---|---|---|
| NSGA2, NSGA3, SPEA2 | Same names | Native variation and selection. MetaMoo uses uniform crossover and Gaussian replacement, pymoo uses SBX and polynomial mutation. NSGA3 uses 36 directions with 35 or 7 divisions. |
| MOEAD | MOEAD | Tchebycheff, 10 neighbors and local mating. MetaMoo uses seeded Dirichlet weights plus axes in 3D, pymoo uses simplex directions. |
| MOPSO | MOPSO-CD | Related swarm variants with different leader and personal-best rules. Both use inertia 0.5, coefficients 1.5, velocity cap 10% and archive budget 36. |
| NSDE, GDE3, NSDER | Same names | DE/rand/1/bin, scale 0.5, crossover 0.7 (GDE3 0.5), uniform initialization and bound clipping. NSDER uses the NSGA3 directions. |
| AGEMOEA2 | AGEMOEA2 | Same algorithm family with native variation and numerical safeguards. |
| BalancedNSGA2, TruthfulNSGA2 | NSGA2 | Baseline comparisons. pymoo does not implement these exact rules in the tested version. |
| SPEA2Plus | SPEA2 | Baseline comparison for the completion variant. |
| CurrentNSGA2, DynamicNSGA2 | NSGA2 with pruning crowding | Related survival rule. The pymoo control has a fixed population. The dynamic run uses 126 epochs with tau 72, growing from 4 to 36 agents for exactly 3,600 evaluations. |

NSGA1, MOGWO and interactive IMOPSO have no direct counterpart in this pymoo version. We excluded them from the paired report. The controls reused across development variants are repeated baselines, so the preview table should be read by row. See [algorithm sources and adaptations](../../docs/variants.md).

### Timing and reproducibility

The machine ran macOS 27.3.1 on ARM64 with 14 logical CPUs and Python 3.12.13. We used ten concurrent workers and set OpenBLAS, OpenMP and Accelerate thread limits to one. Each worker warmed up on ZDT1. Wall time covers `solve` or `minimize`, including initialization, objective evaluation, survival and internal result processing. It excludes constructing the problem and solver, reference downloads, external filtering, quality metrics and file writes. Native batching, copying and archive maintenance affect these times. Shared CPU load and JIT compilation can add variability. Use a single worker for dedicated latency measurements.

The [release](https://github.com/thieu1995/MetaMoo/tree/v0.1.0) used NumPy 2.6.0. [Development](https://github.com/thieu1995/MetaMoo/tree/c87365b) used NumPy 2.5.5 with Numba 0.68.1 for both sides. [The two pruning comparisons](https://github.com/thieu1995/MetaMoo/tree/2ce53e4) used the same development environment. After a native crash in pymoo's compiled pruning routine on this machine, we discarded that partial batch and reran both pairs in full with pymoo's standard Python pruning function. It warned about division on constant columns. All returned objective matrices and scores were finite. Treat pruning times as specific to that backend.

[Reproduction instructions and scripts](https://github.com/thieu1995/MetaMoo/tree/main/benchmarks) include the environment pins, run order, seed validation and an independent replay of metrics from the stored fronts.
