import matplotlib.pyplot as plt
import numpy as np
import pytest

import metamoo as mm
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.evaluator import delta_metric, gamma_metric, igd_metric


@pytest.mark.parametrize(
    "plot",
    [
        mm.ParallelCoordinatePlot,
        mm.HeatmapPlot,
        mm.HistogramPlot,
        mm.RadarPlot,
        mm.ScatterPlot,
        mm.SurfacePlot,
        mm.TradeOffPlot,
        mm.ParetoFrontPlot,
    ],
)
def test_save(plot, tmp_path):
    data = np.random.default_rng(2).random((6, 4))
    path = tmp_path / "out" / "test.png"
    params = {"z_func": np.add} if plot is mm.SurfacePlot else {}
    fig = plot(show_plot=False, save_file_path=path).plot(data, **params)
    assert fig.axes
    assert path.read_bytes().startswith(b"\x89PNG")
    assert not plt.get_fignums()


def test_progress(tmp_path):
    p = get_zdt1_problem()
    model = mm.NSGA2(5, 12, seed=0, save_history=True)
    model.solve(p)
    model.plot_pareto_front(save_file_path=tmp_path / "front", file_exts=["png", ".pdf"])
    assert {f.suffix for f in tmp_path.iterdir()} == {".png", ".pdf"}
    assert len(model.plot_convergence().axes[0].lines[0].get_ydata()) == 5
    assert len(mm.FrontEvolutionPlot().plot(model.history, epochs=[1, 5]).axes[0].collections) == 2
    with pytest.raises(ValueError):
        mm.ConvergencePlot().plot([], p.tpf)
    with pytest.raises(ValueError):
        mm.ParetoFrontPlot().plot(model.pop, objectives=(0, 1))


def test_indicators():
    front = [[0, 2], [1, 1], [2, 0]]
    assert gamma_metric(front[:1], front) == 0
    assert igd_metric(front[:1], front) == pytest.approx(np.sqrt(2))
    assert delta_metric(front, front) == 0
    assert delta_metric(front[:2], front) == pytest.approx(0.5)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_parallel_coordinates_keep_labels_distinct_and_in_order(tmp_path):
    path = tmp_path / "coordinates.png"
    data = np.array([[0, 5, 1], [1, 5, 0]])
    labels = ["North", "South", "North"]
    fig = mm.ParallelCoordinatePlot(show_plot=False, save_file_path=path).plot(
        data, objectives=(3, 2, 1), x_labels=labels
    )
    ax = fig.axes[0]
    assert [label.get_text() for label in ax.get_xticklabels()] == labels
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 1, 2])
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [1, 0, 0])
    assert [text.get_position()[0] for text in ax.texts] == [0, 0, 1, 1, 2, 2]
    assert path.stat().st_size > 0
