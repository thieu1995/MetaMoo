# Archived experiments

The studies here record past releases. You can read the [0.2.0 report](reports/results.md) and the [earlier results](reports/benchmark.md) without running any code. Their dependencies and data are separate from the MetaMoo package, user guide and library CI.

Use the checkout for the study you want to reproduce. On this branch, report scripts use `benchmarks/reports/`. On historical tags the corresponding files are under `docs/`. Run the optional protocol tests with `python -m pytest -q benchmarks/test_protocol.py` after installing `benchmarks/requirements.txt` and pytest in a separate environment.

## Reproduce the 0.2.0 study

Use the v0.2.0 checkout with Python 3.12.13. Run from the repository root. Benchmark dependencies are separate from the library.

```bash
python3.12 -m venv .venv-preview
.venv-preview/bin/python -m pip install -r benchmarks/requirements.txt numpy==2.5.5 numba==0.68.1 .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
.venv-preview/bin/python benchmarks/archive_release.py --verify 0
.venv-preview/bin/python benchmarks/compare.py
```

On the v0.2.0 tag verification replays all 17,700 rows of `docs/data/runs-020.csv` from the concatenated row-major `points` array in `fronts-020.npz`. Each run occupies n_front × objectives numbers. Reference samples are keyed by problem name. Verification needs no remote front download. The comparison script regenerates the detailed tables, figure and `wilcoxon.csv`, using `runs.csv` for historical comparisons. See the [methods](reports/results.md).

To rerun the solvers, start with a fresh checkout and use Bash. pymoo retrieves three reference fronts on first use. Use the same settings to resume a partial run. Collection replaces the local CSV and NPZ files.

```bash
set -e
for group in pymoo MetaMoo many; do
    workers=()
    for index in {0..9}; do
        .venv-preview/bin/python benchmarks/release.py "$group" "$index" &
        workers+=("$!")
    done
    for pid in "${workers[@]}"; do wait "$pid"; done
done
.venv-preview/bin/python benchmarks/archive_release.py
.venv-preview/bin/python benchmarks/archive_release.py --verify 0
.venv-preview/bin/python benchmarks/compare.py
```

The original study repeated entire MetaMoo batches for AGEMOEA2 and MOEAD after fixes. The tag already includes those fixes. To reproduce that timing order, run the ten MetaMoo workers again with `--repeat AGEMOEA2` and then `--repeat MOEAD` before collection. If replacement files exist, the collector requires complete replacement coverage.

## Archived 0.1.0 and preview comparison

Run commands from the repository root. This directory is research tooling. It is excluded from the installed MetaMoo library. See the [methods and results](reports/benchmark.md).

## Replay scores from saved objectives

Use Python 3.12.13. The archived fronts only require NumPy arrays, never Python pickles. Each CSV row corresponds to the next `n_front` rows of the concatenated `points` array. ZDT rows are padded with a third NaN column, which is discarded. Each problem name maps to its unscaled reference front in the same NPZ file.

```bash
python3.12 -m venv .venv-release
.venv-release/bin/python -m pip install -r benchmarks/requirements.txt numpy==2.6.0 metamoo==0.1.0
.venv-release/bin/python benchmarks/verify.py
.venv-release/bin/python benchmarks/report.py
```

The verifier recalculates all 14,820 sets of HV, IGD and IGD_MEAN from raw front values. It checks relative tolerance 1e-10 and absolute tolerance 1e-12. It does not repeat timing measurements. The report script regenerates the three result tables, summary CSV and chart. The overview is a written interpretation of this particular run.

## Rerun optimization

The release environment uses the PyPI package. In the preview environment install the historical version from the corresponding Git commit. For the exact historical implementation use Git commit `c87365b` for `--preview` and `2ce53e4` for `--extra` in separate installations while keeping these scripts. These two commits differ in the current crowding and dynamic variants. Run the commands below outside an activated environment with no PYTHONPATH pointing at a different checkout.

```bash
python3.12 -m venv .venv-preview
.venv-preview/bin/python -m pip install -r benchmarks/requirements.txt numpy==2.5.5 numba==0.68.1 .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
.venv-release/bin/python benchmarks/run.py --smoke
.venv-preview/bin/python benchmarks/run.py --preview --smoke
.venv-preview/bin/python benchmarks/run.py --extra --smoke
```

The first smoke run retrieves three reference files through pymoo. The smoke mode does a short check of every selected problem and pair. Use the following Bash function to launch the four complete batches. Use a clean output directory for a new experiment. Each worker resumes finished pairs by key within its own JSONL file. Keep worker count, settings and environment fixed when resuming.

```bash
run_batch() {
    local interpreter="$1" folder="$2" worker pid
    local -a jobs=()
    shift 2
    for worker in {0..9}; do
        "$interpreter" benchmarks/run.py --worker "$worker" --workers 10 --output "$folder" "$@" &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid" || return 1; done
}
run_batch .venv-release/bin/python benchmarks/output
run_batch .venv-release/bin/python benchmarks/output/long --generations 300
run_batch .venv-preview/bin/python benchmarks/output/preview --preview
run_batch .venv-preview/bin/python benchmarks/output/pruning --extra
```

To replace local result files with the new run, execute the following in a separate checkout. Collection rejects missing seeds, duplicates, invalid counts and non-finite data. Objective vectors and quality metrics can be compared with the archive. Wall times vary with hardware and load.

```bash
.venv-release/bin/python benchmarks/collect.py
.venv-release/bin/python benchmarks/verify.py
.venv-release/bin/python benchmarks/report.py
```

In the CSV, `algorithm` identifies the MetaMoo side of a comparison. `pymoo_algorithm` identifies its control. `library` identifies which side was timed. A control reused across different variants has a separate timing for each pair.
