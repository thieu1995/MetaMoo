"""Build benchmark tables from the published per-run measurements."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

REPORTS = Path("benchmarks/reports")
DATA = REPORTS / "data"
METRICS = ["hv", "igd", "seconds"]
KEYS = ["cohort", "n_eval", "algorithm", "pymoo_algorithm", "problem", "library"]
PROBLEMS = [f"ZDT{i}" for i in range(1, 7)] + [f"DTLZ{i}" for i in range(1, 8)]


def sign(table, metric):
    m = table[metric]
    delta = (m.MetaMoo - m.pymoo) * (1 if metric == "hv" else -1)
    return np.sign(delta.where(delta.abs() > 1e-12, 0))


def chart(medians):
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True, layout="constrained")
    labels = ["NSGA2", "NSGA3", "SPEA2", "MOEAD", "MOPSO"]
    palette = ListedColormap(["#a43b18", "#e7ebed", "#00685d"])
    for ax, metric, title in zip(axes, METRICS, ["Hypervolume ↑", "IGD ↓", "Time ↓"]):
        grid = sign(medians, metric).unstack("algorithm").loc[PROBLEMS, labels]
        ax.imshow(grid, cmap=palette, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks(range(len(grid)), grid.index)
        ax.set_title(title, loc="left", weight="bold", pad=10, color="#182d42")
        for (r, c), s in np.ndenumerate(grid.to_numpy()):
            ax.text(
                c,
                r,
                {1: "M", -1: "P", 0: "="}[s],
                ha="center",
                va="center",
                color="white" if s else "#354550",
            )
        ax.axhline(5.5, color="white", lw=2)
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(
        "10,800 evaluations    ·    M  MetaMoo      P  pymoo      =  equal medians",
        fontsize=14,
        weight="bold",
        color="#182d42",
    )
    fig.savefig(DATA / "outcomes.png", dpi=145)
    plt.close(fig)


def results(frame, title, filename):
    groups = frame.groupby(["algorithm", "problem", "library"])
    med = groups[METRICS].median().unstack()
    text = [
        f"# {title}",
        "",
        "[Protocol and interpretation](benchmark.md) · [CSV by seed](data/runs.csv) · [Summary with quartiles](data/summary.csv)",
        "",
        "Each cell shows **MetaMoo / pymoo** in that order. Medians use 30 seeds. Higher HV, lower IGD and shorter time are preferred. The better median is bold. Equal values within 1e-12 have no emphasis.",
        "",
        "## Counts across 13 problems",
        "",
        "Counts are MetaMoo wins / ties / pymoo wins. Time ratio is the median across problems of MetaMoo time divided by pymoo time. A ratio below 1 indicates lower MetaMoo wall time.",
        "",
        "| MetaMoo | pymoo | HV | IGD | Time | Time ratio |",
        "|---|---|---|---|---|---:|",
    ]
    details = []
    for algo, subset in frame.groupby("algorithm"):
        other = subset.pymoo_algorithm.iloc[0]
        pair = med.loc[algo].loc[PROBLEMS]
        counts = []
        for metric in METRICS:
            s = sign(pair, metric)
            counts.append("/".join(str((s == i).sum()) for i in [1, 0, -1]))
        ratio = (pair.seconds.MetaMoo / pair.seconds.pymoo).median()
        text.append(f"| {algo} | {other} | " + " | ".join(counts) + f" | {ratio:.2f} |")
        details += [
            "",
            f"## {algo} vs {other}",
            "",
            "| Problem | HV ↑ | IGD ↓ | Seconds ↓ |",
            "|---|---:|---:|---:|",
        ]
        for problem, row in pair.iterrows():
            cells = []
            for metric in METRICS:
                a, b = row[metric].MetaMoo, row[metric].pymoo
                left, right = f"{a:.5g}", f"{b:.5g}"
                winner = sign(pair, metric).loc[problem]
                if winner > 0:
                    left = f"**{left}**"
                elif winner < 0:
                    right = f"**{right}**"
                cells.append(f"{left} / {right}")
            details.append(f"| {problem} | " + " | ".join(cells) + " |")
    (REPORTS / filename).write_text("\n".join(text + details) + "\n", encoding="utf8")
    if frame.n_eval.iloc[0] == 10800:
        chart(med)


def main():
    df = pd.read_csv(DATA / "runs.csv")
    groups = df.groupby(KEYS)
    if len(df) != 14820 or not (groups.seed.nunique() == 30).all() or not (groups.size() == 30).all():
        raise ValueError("Incomplete seed coverage")
    summary = groups[METRICS + ["igd_mean", "n_front"]].agg(
        ["mean", "std", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]
    )
    summary.columns = [
        f"{key}_{suffix}"
        for key in METRICS + ["igd_mean", "n_front"]
        for suffix in ("mean", "sd", "median", "q25", "q75")
    ]
    summary["hv_zero_runs"] = groups.hv.apply(lambda x: (x == 0).sum())
    summary.to_csv(DATA / "summary.csv")
    for cohort, budget, title, filename in [
        ("release", 3600, "MetaMoo 0.1.0 at 3,600 evaluations", "short.md"),
        ("release", 10800, "MetaMoo 0.1.0 at 10,800 evaluations", "long.md"),
        ("preview", 3600, "Development variants at 3,600 evaluations", "preview.md"),
    ]:
        results(df[(df.cohort == cohort) & (df.n_eval == budget)], title, filename)


if __name__ == "__main__":
    main()
