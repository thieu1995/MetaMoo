"""Validate every planned comparison and save the measurements and objective vectors."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run import CONTROLS, EXTRA, FIELDS, LIBRARIES, PAIRS, PREVIEW, PROBLEMS, case

OUTPUT = Path("benchmarks/output")
DATA = Path("benchmarks/reports/data")
PLANS = [
    ("release", ".", PAIRS, 3600),
    ("release", "long", PAIRS, 10800),
    ("preview", "preview", PREVIEW, 3600),
    ("preview", "pruning", EXTRA, 3600),
]


def collect():
    rows, fronts = [], []
    for version, folder, algorithms, budget in PLANS:
        missing = set(itertools.product(PROBLEMS, algorithms, range(30), LIBRARIES))
        for path in sorted((OUTPUT / folder).glob("worker-*.jsonl")):
            for line in path.read_text().splitlines():
                for row, front in json.loads(line):
                    problem, algo, seed, lib = row[:4]
                    missing.remove((problem, algo, seed, lib))
                    ref = case(problem).reference
                    f = np.asarray(front)
                    if (
                        row[4] != budget
                        or f.shape != (row[5], ref.shape[1])
                        or not len(f)
                        or not np.isfinite(f).all()
                        or not np.isfinite(row[6:]).all()
                        or min(row[6:]) < 0
                        or row[-1] == 0
                    ):
                        raise ValueError(row)
                    control = {**CONTROLS, "MOPSO": "MOPSO-CD", **dict.fromkeys(EXTRA, "NSGA2-PCD")}.get(
                        algo, algo
                    )
                    rows.append([version, control, *row])
                    fronts.append(np.pad(f, ((0, 0), (0, 3 - f.shape[1])), constant_values=np.nan))
        if missing:
            raise ValueError(f"{len(missing)} missing rows from {folder}")
    df = pd.DataFrame(rows, columns=["cohort", "pymoo_algorithm", *FIELDS])
    df = df.sort_values(["cohort", "n_eval", "algorithm", "problem", "seed", "library"])
    DATA.mkdir(exist_ok=True, parents=True)
    df.to_csv(DATA / "runs.csv", index=False)
    np.savez_compressed(
        "benchmarks/fronts.npz",
        points=np.vstack([fronts[i] for i in df.index]),
        **{name: case(name).reference for name in PROBLEMS},
    )
    print(len(df), "rows,", df.n_eval.sum(), "evaluations")


if __name__ == "__main__":
    collect()
