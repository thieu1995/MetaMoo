"""Rerun the archived design and add paired many-objective DTLZ experiments."""

import argparse
import itertools
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import opfunu.multi_objective as op
import pfevaluator as pf
from pfevaluator.volume import Metric
from pymoo.core.problem import Problem
from pymoo.problems import get_problem
from run import EXTRA, LIBRARIES, PAIRS, PREVIEW, PROBLEMS, Case, case, metrics, optimize

OUTPUT = Path("benchmarks/output/v020")
CLASSIC = [
    (p, a, g)
    for g, algorithms in [(100, PAIRS + PREVIEW + EXTRA), (300, PAIRS)]
    for p, a in itertools.product(PROBLEMS, algorithms)
]


MANY = [
    (f"DTLZ{i}-{m}", a, 100)
    for i, m, a in itertools.product(range(1, 5), [5, 8, 10, 15], ["NSGA2", "NSGA3", "NSDER"])
]


class ManyCase(Case):
    def __init__(self, name):
        family, width = name.split("-")
        m = int(width)
        d = m + (4 if family == "DTLZ1" else 9)
        Problem.__init__(self, n_var=d, n_obj=m, xl=0, xu=1)
        # Axis directions and a fixed simplex sample, identical on both sides.
        rng = np.random.default_rng(2026)
        self.divisions = None
        self.directions = np.vstack([np.eye(m), rng.dirichlet(np.ones(m), 36 - m)])
        if family == "DTLZ2":
            backend = op.DTLZ2(n_obj=m)
            self.batch = backend.evaluate_batch
            self.reference = backend.pareto_front(1000)
        else:
            backend = get_problem(family.lower(), n_var=d, n_obj=m)
            self.batch = backend.evaluate
            refs = np.vstack([np.eye(m), rng.dirichlet(np.ones(m), 1000 - m)])
            self.reference = backend.pareto_front(ref_dirs=refs)


@lru_cache(None)
def problem_for(name):
    return ManyCase(name) if "-" in name else case(name)


def score(front, reference):
    if reference.shape[1] <= 3:
        return metrics(front, reference)
    low, span = reference.min(axis=0), np.ptp(reference, axis=0)
    a, r = (front - low) / span, (reference - low) / span
    point = np.full(a.shape[1], 1.1)
    # Zero-volume anchor fixes pfevaluator's sampling region across all fronts.
    anchor = np.zeros_like(point)
    anchor[0] = point[0]
    boxes = np.clip(a, 0, point)
    boxes = boxes[(boxes < point).all(axis=1)]
    if len(boxes):
        boxes = np.vstack([boxes, anchor, anchor[::-1]])
        hv = Metric(boxes, r).approximate_hypervolume(hv_point=point, samples=32768, seed=2026)
    else:
        hv = 0.0
    igd = pf.metric_tpfront(a, r, ["IGD", "IGD_MEAN"])
    return hv, igd["IGD"], igd["IGD_MEAN"]


def measure(name, algorithm, generations, seed, library):
    problem = problem_for(name)
    front, seconds, count = optimize(problem, algorithm, library, seed, generations, vectorized=True)
    scores = score(front, problem.reference)
    row = (name, algorithm, seed, library, count, len(front), *scores, seconds)
    return row, front.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=LIBRARIES + ["many"])
    parser.add_argument("worker", type=int)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--repeat", choices=["AGEMOEA2", "MOEAD"])
    args = parser.parse_args()
    if args.repeat and args.group != "MetaMoo":
        parser.error("--repeat requires MetaMoo")
    if not 0 <= args.worker < args.workers:
        parser.error("Invalid worker")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    label = {"AGEMOEA2": "age", "MOEAD": "moead"}.get(args.repeat, args.group)
    path = OUTPUT / f"{label}-{args.worker}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            for row, _ in json.loads(line):
                done.add((row[0], row[1], row[4] // 36, row[2]))
    plan = MANY if args.group == "many" else CLASSIC
    if args.repeat:
        plan = [entry for entry in plan if entry[1] == args.repeat]
    tasks = [(*entry, seed) for entry in plan for seed in range(30)]
    random.Random(2026).shuffle(tasks)
    for algo in sorted({a for _, a, _ in plan}):
        for lib in LIBRARIES if args.group == "many" else [args.group]:
            measure("ZDT1", algo, 9 if algo in EXTRA else 3, 100, lib)
    with path.open("a") as out:
        for key in tasks[args.worker :: args.workers]:
            if key not in done:
                libs = [args.group]
                if args.group == "many":
                    libs = LIBRARIES if key[-1] % 2 == 0 else LIBRARIES[::-1]
                results = [measure(*key, lib) for lib in libs]
                print(json.dumps(results, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
