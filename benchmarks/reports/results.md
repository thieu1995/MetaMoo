# MetaMoo 0.2.0 benchmark results

**The new release runs faster on most problems. Solution quality depends on the evaluation budget.** At 10,800 evaluations, NSGA-II and NSGA-III each achieved lower median IGD than 0.1.0 on 10 of 13 problems. At 3,600 evaluations, each did so on just four. For a tight budget, compare settings on your own objectives before switching defaults.

[Changes by algorithm](changes.md) · [ZDT and DTLZ vs pymoo](classic.md) · [5–15 objectives](many.md) · [Per-seed data](data/runs-020.csv) · [Wilcoxon results](data/wilcoxon.csv)

## What changed since 0.1.0?

![Speedup and change in IGD wins at two evaluation budgets for five algorithms](data/changes-020.png)

The table uses **better / tied / worse** median counts for 0.2.0. Each comparison covers one algorithm on one problem at one budget, with 30 independent seed IDs per implementation. Speedup is the median across comparisons of the baseline median time divided by the new median time.

| Baseline | Evaluations | Comparisons | HV ↑ | IGD ↓ | Seconds ↓ |
|---|---:|---:|---:|---:|---:|
| 0.1.0 | 3,600 | 65 | 7/35/23 | 13/26/26 | 60/0/5 |
| 0.1.0 | 10,800 | 65 | 23/31/11 | 29/26/10 | 59/0/6 |
| Nine earlier preview variants | 3,600 | 117 | 33/26/58 | 50/0/67 | 117/0/0 |

- **SPEA2** was 10.24× faster at 3,600 evaluations and 12.68× faster at 10,800. At the larger budget median IGD improved on nine problems and worsened on four.
- **NSGA-II and NSGA-III** had median speedups of 5.21× and 5.30× at 10,800 evaluations. At this budget, after multiple-testing correction across all classic problems and both budgets, IGD favored 0.2.0 in 25 of the 65 comparisons across five algorithms and 0.1.0 in four.
- **MOPSO and MOEA/D** retained the same median HV and IGD at both budgets. MOPSO ran about 2.4× faster. MOEA/D's median time ratio was close to one.
- **GDE3, NSDE and NSDE-R** ran 8.70×, 8.44× and 6.55× faster than their preview versions. NSDE improved median IGD on eight of 13 problems. GDE3 improved on seven and NSDE-R on five.

The [archived study](benchmark.md) supplies the 0.1.0 and preview baselines. Their environments and timing sessions differ from this run. New defaults change both the search trajectory and computation cost. These measurements cannot isolate the effect of a single optimization.

## Comparison with pymoo 0.6.2.1

| Problems | Evaluations | Comparisons | HV ↑ | IGD ↓ | Seconds ↓ | Median speedup |
|---|---:|---:|---:|---:|---:|---:|
| ZDT and DTLZ, 14 pairs | 3,600 | 182 | 35/56/91 | 40/0/142 | 182/0/0 | 3.50× |
| ZDT and DTLZ, five pairs | 10,800 | 65 | 13/15/37 | 16/0/49 | 65/0/0 | 4.24× |
| DTLZ1–4, 5–15 objectives, three pairs | 3,600 | 48 | 0/30/18 | 5/0/43 | 48/0/0 | 2.44× |

**pymoo found better approximations more often at equal evaluation counts.** On the many-objective suite pymoo had lower median IGD in 43 of 48 comparisons. Fourteen favored pymoo after correction and none favored MetaMoo. Both sides had zero median HV in 30 comparisons. An approximation outside the reference box or a dominated volume too small to sample can give zero. Use IGD alongside HV in these cases.

The timing advantage holds for these low-cost functions on this machine. An expensive simulation or a different batch interface can change the result. A fixed wall-time experiment would answer a different question.

## How the experiment ran

The archive contains **17,700 timed runs and 91,800,000 objective evaluations**. Every comparison uses seeds 0–29, population 36 and an evaluation counter check that includes initialization. The dynamic population follows the same schedule as the [original design](benchmark.md). The 14 classic pairs ran at 3,600 evaluations. NSGA-II, NSGA-III, SPEA2, MOEA/D and MOPSO also ran at 10,800. The two budgets share seeds. Their results are reported separately.

- **Problems.** The original 13 problems retain the [same sources, reference samples and encoding](benchmark.md). opfunu 1.2.0 supplies ZDT1–4, ZDT6 and DTLZ2. pymoo supplies the others. ZDT5 uses a 0.5 bit threshold on real vectors.
- **Operators.** Generational genetic algorithms now use bounded SBX and polynomial mutation for FloatVar defaults. NSGA-II uses rank and crowding tournaments and NSGA-III uses rank tournaments. MetaMoo uses batch objectives except for sequential MOEA/D. Both sides use their own selection and variation implementations. MOPSO-CD and the pruning, NSGA-II and SPEA2 controls for related variants are labeled in the tables. We retained pymoo's Python pruning implementation for both pruning comparisons. NSGA1, MOGWO and IMOPSO have no paired control in this experiment.
- **Many objectives.** NSGA-II, NSGA-III and NSDE-R ran on DTLZ1–4 with 5, 8, 10 and 15 objectives. Decision counts are M+4 for DTLZ1 and M+9 otherwise. Both reference-based methods share 36 directions including the M axes and a uniform Dirichlet sample seeded with 2026. Each problem has 1,000 reference points. DTLZ2 uses opfunu's front. The others use pymoo's front from axes and a separate draw of simplex directions.
- **Fronts and scores.** We retained unique non-dominated final population objectives, using the archive for the swarm pair. We scaled objectives using the minima and ranges of the reference sample. pfevaluator 1.2.0 calculates IGD as the Euclidean norm of nearest distances divided by the reference count. The CSV also records the mean nearest distance. For HV the upper corner is 1.1 on every normalized axis. HV is exact for two and three objectives. Higher dimensions use pfevaluator's Monte Carlo estimator with 32,768 common uniform samples and seed 2026. Two zero-volume boundary boxes fix the sampling origin at zero. The estimates have sampling error. Compare values within a problem and dimension.
- **Statistics.** Median differences within 1e-12 count as ties. The CSV reports exact two-sided Wilcoxon signed-rank tests on 30 paired differences by seed. We orient gains toward 0.2.0, round differences to 12 decimal places, omit zeros and use average ranks for ties. All-zero comparisons have p = 1. We enumerate the signed-rank distribution by dynamic programming. Holm correction uses separate families for each metric, baseline type (previous or pymoo) and suite (classic or many). Each classic family includes 247 tests across both budgets and each many-objective family includes 48. Significance requires adjusted p < 0.05. Positive rank-biserial effect favors MetaMoo 0.2.0. Median and signed-rank directions can differ. Matching seed IDs does not guarantee shared initial populations. The signed-rank interpretation assumes independent, symmetric paired differences. Repeated controls and related variants make the win counts descriptive.
- **Timing.** Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1 ran on macOS ARM64 with ten workers and single-threaded numerical libraries. Timings cover solve or minimize with initialization and exclude external scoring, file writes and warmups. Classic runs used separate shuffled batches for each library. The final AGE-MOEA-II and MOEA/D measurements replaced all earlier runs of those algorithms after numerical and performance fixes. Many-objective pairs ran in the same worker with order alternating by seed. Shared load and batch order can affect times and their p-values.

[Reproduce the study](https://github.com/thieu1995/MetaMoo/tree/v0.2.0/benchmarks) or [download the stored fronts](https://github.com/thieu1995/MetaMoo/blob/v0.2.0/benchmarks/fronts-020.npz) to replay all scores.
