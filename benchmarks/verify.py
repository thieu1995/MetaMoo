"""Recompute every reported quality indicator without rerunning the solvers."""

import argparse

import numpy as np
import pandas as pd
from run import metrics


def verify(worker, workers):
    df = pd.read_csv("benchmarks/reports/data/runs.csv")
    with np.load("benchmarks/fronts.npz", allow_pickle=False) as data:
        points = data["points"]
        references = {name: data[name] for name in df.problem.unique()}
    offset = 0
    for i, row in enumerate(df.itertuples()):
        ref = references[row.problem]
        front = points[offset : offset + row.n_front, : ref.shape[1]]
        offset += row.n_front
        if i % workers != worker:
            continue
        np.testing.assert_allclose(
            metrics(front, ref), [row.hv, row.igd, row.igd_mean], rtol=1e-10, atol=1e-12
        )
    if offset != len(points):
        raise ValueError("Unexpected number of stored points")
    print("Verified partition", worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    verify(args.worker, args.workers)
