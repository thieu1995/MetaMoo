"""Collect 0.2.0 results, or independently verify stored indicators."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from release import CLASSIC, MANY, OUTPUT, problem_for, score
from run import CONTROLS, EXTRA, FIELDS, LIBRARIES

FILE = Path("benchmarks/reports/data/runs-020.csv")
ARCHIVE = Path("benchmarks/fronts-020.npz")
CONTROL = {**CONTROLS, "MOPSO": "MOPSO-CD", **dict.fromkeys(EXTRA, "NSGA2-PCD")}


def expected():
    return {(p, a, s, lib, 36 * g) for p, a, g in CLASSIC + MANY for s in range(30) for lib in LIBRARIES}


def collect():
    missing = expected()
    results = []
    refs = {name: problem_for(name).reference for name, _, _ in CLASSIC + MANY}
    repeated = {
        algo
        for algo, label in [("AGEMOEA2", "age"), ("MOEAD", "moead")]
        if any(OUTPUT.glob(label + "-*.jsonl"))
    }
    for path in sorted(OUTPUT.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            for row, front in json.loads(line):
                if path.name.startswith("MetaMoo-") and row[1] in repeated:
                    continue
                missing.remove(tuple(row[:5]))
                name, algo = row[:2]
                f = np.asarray(front)
                m = refs[name].shape[1]
                if (
                    f.shape != (row[5], m)
                    or not len(f)
                    or not np.isfinite(f).all()
                    or not np.isfinite(row[6:]).all()
                    or min(row[6:]) < 0
                    or row[-1] == 0
                ):
                    raise ValueError(row)
                results.append(([m, CONTROL.get(algo, algo), *row], f.ravel()))
    if missing:
        raise ValueError(f"Missing {len(missing)} measurements")
    rows, fronts = zip(*sorted(results, key=lambda pair: pair[0]))
    frame = pd.DataFrame(rows, columns=["objectives", "pymoo_algorithm", *FIELDS])
    frame.to_csv(FILE, index=False)
    np.savez_compressed(ARCHIVE, points=np.concatenate(fronts), **refs)
    print(len(frame), "runs,", frame.n_eval.sum(), "evaluations")


def verify(worker, workers):
    frame = pd.read_csv(FILE)
    missing = expected()
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        refs = {name: archive[name] for name in frame.problem.unique()}
        points = archive["points"]
    start = 0
    for i, row in enumerate(frame.itertuples()):
        missing.remove((row.problem, row.algorithm, row.seed, row.library, row.n_eval))
        end = start + row.objectives * row.n_front
        if i % workers == worker:
            front = points[start:end].reshape(row.n_front, row.objectives)
            np.testing.assert_allclose(
                score(front, refs[row.problem]), [row.hv, row.igd, row.igd_mean], rtol=1e-10, atol=1e-12
            )
        start = end
    if start != len(points) or missing:
        raise ValueError("Archive does not match experiment plan")
    print("Verified partition", worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=int, metavar="WORKER")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.verify is None:
        collect()
    elif 0 <= args.verify < args.workers:
        verify(args.verify, args.workers)
    else:
        parser.error("Invalid worker")
