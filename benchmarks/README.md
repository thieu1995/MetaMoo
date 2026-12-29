# Reproduce the 30-seed comparison

Run commands from the repository root. This directory is research tooling. It is excluded from the installed MetaMoo library. See the [methods and results](../docs/benchmark.md).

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

The release environment uses the PyPI package. In the preview environment install this checkout. For the exact historical implementation use Git commit `c87365b` for `--preview` and `2ce53e4` for `--extra` in separate installations while keeping these scripts. These two commits differ in the current crowding and dynamic variants. Run the commands below outside an activated environment with no PYTHONPATH pointing at a different checkout.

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
