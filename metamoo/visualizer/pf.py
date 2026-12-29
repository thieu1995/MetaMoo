"""Compatibility helper for comparing the population and external archive."""

from metamoo.visualizer.progress import ParetoFrontPlot


def plot_pareto_front(solutions, archive_pf, true_pf=None, title="Pareto Front Approximation"):
    return ParetoFrontPlot(title=title, show_plot=True).compare(
        {"Population": solutions, "Archive": archive_pf}, true_pf
    )
