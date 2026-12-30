"""Choose print speeds that meet a throughput target with low power consumption.

Run from the repository root after installing MetaMoo with
    python examples/exam_nsga2.py --save printing.png
"""

import argparse

from metamoo import NSGA2, FloatVar, Problem


def printing(x):
    """Return power in kW and output in pages per minute for two printers."""
    # A speed of 0 means off and 1 means full speed. The coefficients are illustrative.
    a, b = x
    return 1.5 * a**2 + 0.6 * b**2, 60 * a + 40 * b


def build():
    problem = Problem(
        FloatVar([0, 0], [1, 1], name="speeds"),
        objectives=printing,
        directions=("min", "max"),
    )
    # Keep the whole front so you can change the throughput target after solving.
    return problem, NSGA2(epoch=40, pop_size=60, seed=42)


def choose(front, minimum_rate):
    """Find the lowest-power plan among those meeting the requested output."""
    eligible = [a for a in front if a.objectives[1] >= minimum_rate]
    return min(eligible, key=lambda a: a.objectives[0], default=None)


def plot_choice(model, target, path):
    """Annotate a MetaMoo figure with a production target in the original units."""
    fig = model.plot_pareto_front(show_plot=False, fig_size=(9, 4.3))
    ax = fig.axes[0]
    ax.set(xlabel="Power draw (kW)", ylabel="Output (pages per minute)", ylim=(0, 108))
    ax.set_title("Power and throughput for two printers", pad=12, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend().remove()
    ax.axhline(target, color="#0b7568", ls="--", lw=1.3)
    ax.text(0, target + 3, f"Target of {target} pages/min", color="#0b7568")
    plan = choose(model.best_front, target)
    if plan is not None:
        power, output = plan.objectives
        ax.scatter(power, output, s=105, color="#dc5508", edgecolor="white", zorder=4)
        ax.annotate(
            f"Lowest power meeting the target\n{power:.2f} kW at {output:.1f} pages/min",
            xy=(power, output),
            xytext=(1.23, 36),
            color="#862e05",
            arrowprops={"arrowstyle": "->", "color": "#dc5508", "shrinkB": 7},
        )
    fig.savefig(path, dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="Optional filename for the annotated front")
    args = parser.parse_args()
    task, solver = build()
    solver.solve(task)
    if args.save:
        plot_choice(solver, 70, args.save)
    for rate in (50, 70, 90):
        plan = choose(solver.best_front, rate)
        if plan is None:
            print("No plan found for", rate, "pages per minute")
            continue
        power, output = plan.objectives
        print(
            f"Target {rate} pages/min, speeds {plan.solution.round(3)}, {power:.2f} kW, {output:.1f} pages/min"
        )
