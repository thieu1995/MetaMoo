"""Paired release benchmark. Run from the checkout with the benchmark requirements installed."""

import argparse
import itertools
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import opfunu.multi_objective as op
import pfevaluator as pf
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.mopso_cd import MOPSO_CD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.problem import Problem
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

import metamoo as mm

PROBLEMS = [f"ZDT{i}" for i in range(1, 7)] + [f"DTLZ{i}" for i in range(1, 8)]
PAIRS = ["NSGA2", "NSGA3", "SPEA2", "MOEAD", "MOPSO"]
PREVIEW = ["NSDE", "GDE3", "NSDER", "AGEMOEA2", "BalancedNSGA2", "TruthfulNSGA2", "SPEA2Plus"]
EXTRA = ["CurrentNSGA2", "DynamicNSGA2"]
CONTROLS = {"BalancedNSGA2": "NSGA2", "TruthfulNSGA2": "NSGA2", "SPEA2Plus": "SPEA2"}
LIBRARIES = ["MetaMoo", "pymoo"]
N = 36
GENERATIONS = 100
FIELDS = ["problem", "algorithm", "seed", "library", "n_eval", "n_front", "hv", "igd", "igd_mean", "seconds"]


class Case(Problem):
    """Share a backend for single-candidate and vectorized evaluations."""

    def __init__(self, name):
        if hasattr(op, name):
            p = getattr(op, name)()
            self.batch = p.evaluate_batch
            reference = p.pareto_front(1000)
            super().__init__(n_var=p.ndim, n_obj=p.n_obj, xl=p.lb, xu=p.ub)
        else:
            if name == "ZDT5":
                p = get_problem("zdt5")
                reference = p.pareto_front(n_pareto_points=31)
                self.batch = lambda x: p.evaluate(x >= 0.5)
            else:
                dims = {"DTLZ1": 7, "DTLZ7": 22}.get(name, 12)
                p = get_problem(name.lower(), n_var=dims, n_obj=3)
                self.batch = p.evaluate
                if name in ("DTLZ1", "DTLZ3", "DTLZ4"):
                    reference = p.pareto_front(
                        ref_dirs=get_reference_directions("das-dennis", 3, n_partitions=43)
                    )
                else:
                    reference = p.pareto_front()
                    indices = np.random.default_rng(0).choice(len(reference), 1000, replace=False)
                    reference = reference[indices]
            super().__init__(n_var=p.n_var, n_obj=p.n_obj, xl=p.xl, xu=p.xu)
        self.reference = reference
        self.divisions = 35 if self.n_obj == 2 else 7
        self.directions = get_reference_directions("das-dennis", self.n_obj, n_partitions=self.divisions)

    def single(self, x):
        return self.batch(x[None, :])[0]

    def _evaluate(self, x, out, **kwargs):
        out["F"] = self.batch(x)


@lru_cache(None)
def case(name):
    return Case(name)


def optimize(problem, algorithm, library, seed, generations, *, vectorized=False):
    if library == "MetaMoo":
        task = mm.Problem(
            mm.FloatVar(problem.xl, problem.xu),
            objectives=problem.single,
            n_objs=problem.n_obj,
            **({"objectives_batch": problem.batch} if vectorized and algorithm != "MOEAD" else {}),
        )
        options = {"n_divisions": problem.divisions} if algorithm in ("NSGA3", "NSDER") else {}
        if options and problem.n_obj > 3:
            options = {"ref_dirs": problem.directions}
        epochs = generations - 1
        if algorithm == "DynamicNSGA2":
            # With tau=72, four phases use 18*4+9*8+5*16+3*32 offspring.
            # The remaining generations use N=36. Include four initial evaluations.
            epochs = 35 + (generations * N - 324) // N if generations >= 9 else 2
            options = {"tau": 72}
        solver = getattr(mm, algorithm)(epoch=epochs, pop_size=N, seed=seed, **options)
        start = time.perf_counter()
        solver.solve(task)
        seconds = time.perf_counter() - start
        values = (
            np.array([a.objectives for a in solver.archive])
            if algorithm == "MOPSO"
            else solver.pop.get_objectives()
        )
        count = solver.nfe_counter
    else:
        if algorithm in EXTRA:
            from pymoo.functions.standard.pruning_cd import calc_pcd
            from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
            from pymoo.operators.survival.rank_and_crowding.metrics import FunctionalDiversity

            solver = NSGA2(
                pop_size=N,
                survival=RankAndCrowding(
                    crowding_func=FunctionalDiversity(calc_pcd, filter_out_duplicates=True)
                ),
            )
        elif algorithm in ("GDE3", "NSDE", "NSDER"):
            from pymoo.algorithms.moo.gde3 import GDE3
            from pymoo.algorithms.moo.nsde import NSDE
            from pymoo.algorithms.moo.nsder import NSDER
            from pymoo.operators.sampling.rnd import FloatRandomSampling

            cls = {"GDE3": GDE3, "NSDE": NSDE, "NSDER": NSDER}[algorithm]
            options = {"ref_dirs": problem.directions} if algorithm == "NSDER" else {}
            solver = cls(
                pop_size=N, F=0.5, gamma=0, sampling=FloatRandomSampling(), de_repair="to-bounds", **options
            )
        elif algorithm == "AGEMOEA2":
            from pymoo.algorithms.moo.age2 import AGEMOEA2

            solver = AGEMOEA2(pop_size=N)
        elif algorithm == "MOEAD":
            solver = MOEAD(
                ref_dirs=problem.directions,
                n_neighbors=10,
                prob_neighbor_mating=1.0,
                decomposition=Tchebicheff(),
            )
        elif algorithm == "MOPSO":
            solver = MOPSO_CD(pop_size=N, archive_size=N, w=0.5, c1=1.5, c2=1.5, max_velocity_rate=0.1)
        elif algorithm == "NSGA3":
            solver = NSGA3(ref_dirs=problem.directions, pop_size=N)
        else:
            solver = {"NSGA2": NSGA2, "SPEA2": SPEA2}[CONTROLS.get(algorithm, algorithm)](pop_size=N)
        start = time.perf_counter()
        result = minimize(problem, solver, termination=("n_gen", generations), seed=seed, verbose=False)
        seconds = time.perf_counter() - start
        count = result.algorithm.evaluator.n_eval
        values = (result.algorithm.archive if algorithm == "MOPSO" else result.pop).get("F")
    if count != N * generations or not np.isfinite(values).all():
        raise ValueError((algorithm, library, seed, count))
    values = np.unique(values, axis=0)
    return values[NonDominatedSorting().do(values, only_non_dominated_front=True)], seconds, count


def metrics(front, reference):
    low, span = reference.min(axis=0), np.ptp(reference, axis=0)
    a, r = (front - low) / span, (reference - low) / span
    point = np.full(a.shape[1], 1.1)
    # Outside boxes contribute zero volume, but still participate in IGD.
    hv = pf.metric_volume(np.minimum(a, point), r, ["HV"], hv_point=point)["HV"]
    igd = pf.metric_tpfront(a, r, ["IGD", "IGD_MEAN"])
    return hv, igd["IGD"], igd["IGD_MEAN"]


def run_pair(name, algorithm, seed, generations=GENERATIONS):
    problem = case(name)
    results = []
    for library in LIBRARIES if seed % 2 == 0 else LIBRARIES[::-1]:
        front, seconds, count = optimize(problem, algorithm, library, seed, generations)
        scores = metrics(front, problem.reference)
        row = (name, algorithm, seed, library, count, len(front), *scores, seconds)
        results.append((row, front.tolist()))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/output"))
    parser.add_argument("--generations", type=int, choices=(100, 300), default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    algorithms = EXTRA if args.extra else PREVIEW if args.preview else PAIRS
    if not 0 <= args.worker < args.workers:
        parser.error("worker index out of range")
    if args.smoke:
        for name in PROBLEMS:
            for algo in algorithms:
                run_pair(name, algo, 0, 9 if args.extra else 3)
            print(name, case(name).reference.shape, flush=True)
        return
    args.output.mkdir(exist_ok=True, parents=True)
    tasks = list(itertools.product(PROBLEMS, algorithms, range(30)))
    random.Random(2026).shuffle(tasks)
    path = args.output / f"worker-{args.worker}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            done.add(tuple(json.loads(line)[0][0][:3]))
    for algo in algorithms:
        run_pair("ZDT1", algo, 100, 9 if args.extra else 3)
    with path.open("a") as out:
        for key in tasks[args.worker :: args.workers]:
            if key not in done:
                print(
                    json.dumps(run_pair(*key, generations=args.generations), allow_nan=False),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
