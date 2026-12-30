"""Paired 30-seed summaries, exact signed-rank tests and family-wise error control."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DATA = Path("benchmarks/reports/data")
KEYS = ["problem", "algorithm", "n_eval", "seed"]
METRICS = ["hv", "igd", "seconds"]
EPS = 1e-12


def signed_rank(delta):
    """Two-sided exact Wilcoxon signed ranks, excluding zeros and retaining tied midranks."""
    delta = np.round(np.asarray(delta, dtype=float), 12)
    d = delta[delta != 0]
    if not len(d):
        return 0, 0.0, 0.0, 1.0
    if len(d) > 30:
        raise ValueError("This exact implementation is for the 30-seed design")
    # Twice the average ranks are integers even for tied magnitudes.
    ranks = (2 * rankdata(np.abs(d))).astype(int)
    total = int(ranks.sum())
    positive = int(ranks[d > 0].sum())
    tail = min(positive, total - positive)
    ways = np.zeros(total + 1, dtype=np.int64)
    ways[0] = 1
    for r in ranks:
        ways[r:] = ways[r:] + ways[:-r]
    p = min(1.0, 2 * int(ways[: tail + 1].sum()) / 2 ** len(d))
    return len(d), tail / 2, 2 * positive / total - 1, p


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty_like(p, dtype=float)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def compare(frame, old):
    base = frame[frame.library == "MetaMoo"].set_index(KEYS).sort_index()
    other = frame[frame.library == "pymoo"].set_index(KEYS).sort_index()
    previous = old[old.library == "MetaMoo"].set_index(KEYS).sort_index()
    if not base.index.equals(other.index) or not base[base.objectives <= 3].index.equals(previous.index):
        raise ValueError("Unmatched seed keys")
    rows = []
    for control, opponent in [("pymoo", other), ("previous", previous)]:
        for (problem, algo, budget), ref in opponent.groupby(level=KEYS[:-1]):
            cur = base.loc[ref.index]
            if list(cur.index.get_level_values("seed")) != list(range(30)):
                raise ValueError("Seed coverage mismatch")
            width = cur.objectives.iloc[0]
            group = "many" if width > 3 else "classic"
            label = ref.pymoo_algorithm.iloc[0] if control == "pymoo" else ref.cohort.iloc[0]
            for metric in METRICS:
                a = cur[metric].to_numpy()
                b = ref[metric].to_numpy()
                direction = 1 if metric == "hv" else -1
                delta = (a - b) * direction
                diff = direction * (np.median(a) - np.median(b))
                n, w, effect, p = signed_rank(delta)
                rows.append(
                    dict(
                        group=group,
                        comparison=control,
                        baseline=label,
                        problem=problem,
                        objectives=width,
                        algorithm=algo,
                        n_eval=budget,
                        metric=metric,
                        median=np.median(a),
                        baseline_median=np.median(b),
                        q25=np.quantile(a, 0.25),
                        q75=np.quantile(a, 0.75),
                        mean=np.mean(a),
                        std=np.std(a, ddof=1),
                        median_paired_gain=np.median(delta),
                        better=int(np.sign(diff)) if abs(diff) > EPS else 0,
                        n_nonzero=n,
                        W=w,
                        rank_biserial=effect,
                        p=p,
                    )
                )
    out = pd.DataFrame(rows)
    family = ["group", "comparison", "metric"]
    out["p_holm"] = out.groupby(family).p.transform(holm)
    out["significant"] = np.where(out.p_holm < 0.05, np.sign(out.rank_biserial), 0).astype(int)
    return out


def counts(df, column):
    return "/".join(str((df[column] == i).sum()) for i in [1, 0, -1])


def tables(stats, group, comparison, title, filename):
    data = stats[(stats.group == group) & (stats.comparison == comparison)]
    rows = [
        f"# {title}",
        "",
        "[Methods and conclusions](results.md) · [All paired tests](data/wilcoxon.csv) · [Raw measurements](data/runs-020.csv)",
        "",
        "Each cell gives the 0.2.0 median followed by the comparison median over 30 seeds. **Bold** marks the better median. A † marks a two-sided Wilcoxon result with Holm-adjusted p < 0.05. See the CSV for effect direction, exact p-values, quartiles and paired differences.",
        "",
    ]
    if group == "many":
        rows.extend(
            ["HV is a Monte Carlo estimate. The suffix of each problem name gives the objective count.", ""]
        )
    if comparison == "previous":
        rows.extend(
            [
                "The release baseline is MetaMoo 0.1.0. The preview baseline is the earlier development implementation of the nine new algorithms. Timings compare separate measurement sessions.",
                "",
            ]
        )
    for budget, table in data.groupby("n_eval"):
        rows.extend(
            [
                f"## {budget:,} evaluations",
                "",
                "Counts are better / tied / worse by median. Speedup is the median of the per-problem time ratios (comparison / 0.2.0). Values above one favor 0.2.0.",
                "",
                "| Algorithm | Comparison | HV ↑ | IGD ↓ | Time ↓ | Speedup |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        detail = []
        for algo, part in table.groupby("algorithm"):
            baseline = part.baseline.iloc[0]
            times = part[part.metric == "seconds"]
            speed = (times.baseline_median / times["median"]).median()
            values = " | ".join(counts(part[part.metric == m], "better") for m in METRICS)
            rows.append(f"| {algo} | {baseline} | {values} | {speed:.2f}× |")
            detail.extend(
                [
                    "",
                    f"### {algo} at {budget:,}",
                    "",
                    "| Problem | HV ↑ | IGD ↓ | Seconds ↓ |",
                    "|---|---:|---:|---:|",
                ]
            )
            for (problem, width), sub in part.sort_values(["objectives", "problem"]).groupby(
                ["problem", "objectives"], sort=False
            ):
                cells = []
                for m in METRICS:
                    row = sub[sub.metric == m].iloc[0]
                    a, b = f"{row['median']:.5g}", f"{row.baseline_median:.5g}"
                    if row.better == 1:
                        a = f"**{a}**"
                    if row.better == -1:
                        b = f"**{b}**"
                    cells.append(f"{a} / {b}" + (" †" if row.significant else ""))
                detail.append(f"| {problem} | " + " | ".join(cells) + " |")
        rows.extend(detail + [""])
    (DATA.parent / filename).write_text("\n".join(rows), encoding="utf-8")


def plot_changes(stats):
    import matplotlib.pyplot as plt

    names = ["NSGA2", "NSGA3", "SPEA2", "MOPSO", "MOEAD"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    data = stats[stats.baseline == "release"]
    y = np.arange(len(names))
    for budget, offset, color in [(3600, -0.19, "#27638a"), (10800, 0.19, "#00715a")]:
        sub = data[data.n_eval == budget]
        times = sub[sub.metric == "seconds"].copy()
        times["speed"] = times.baseline_median / times["median"]
        speed = times.groupby("algorithm").speed.median().loc[names]
        igd = sub[sub.metric == "igd"].groupby("algorithm").better.sum().loc[names]
        for ax, values in zip(axes, [speed, igd]):
            bars = ax.barh(y + offset, values, height=0.33, color=color, label=f"{budget:,} evaluations")
            ax.bar_label(bars, fmt="%.2f×" if ax is axes[0] else "%+d", padding=4, fontsize=9)
    for ax, title in zip(axes, ["Median speedup over 0.1.0", "IGD wins minus losses across 13 problems"]):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.axvline(1 if ax is axes[0] else 0, color="#667380", lw=1, ls="--", zorder=0)
    axes[0].set_xlim(0, 15)
    axes[1].set_xlim(-8, 9)
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(DATA / "changes-020.png", dpi=150)
    plt.close(fig)


def main():
    runs = pd.read_csv(DATA / "runs-020.csv")
    old = pd.read_csv(DATA / "runs.csv")
    stats = compare(runs, old)
    stats.to_csv(DATA / "wilcoxon.csv", index=False)
    plot_changes(stats)
    tables(stats, "classic", "previous", "What changed in MetaMoo 0.2.0?", "changes.md")
    tables(stats, "classic", "pymoo", "MetaMoo 0.2.0 vs pymoo on ZDT and DTLZ", "classic.md")
    tables(stats, "many", "pymoo", "Many-objective DTLZ results", "many.md")
    for key, df in stats.groupby(["group", "comparison", "n_eval", "metric"]):
        print(key, counts(df, "better"), counts(df, "significant"))


if __name__ == "__main__":
    main()
