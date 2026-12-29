"""Interactive leader selection. Imported only when the Tk chooser is requested."""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist


def hierarchical_clustering(df):
    """Order rows by Ward linkage."""
    if len(df) < 2:
        return df
    return df.iloc[leaves_list(linkage(pdist(df.to_numpy()), method="ward"))]


def select_leaders_by_human_interaction(swarm):
    """Select rows by original archive position, preserving selections across sorts."""
    variables = np.array([a.solution for a in swarm])
    objectives = np.array([a.objectives for a in swarm])
    values = np.column_stack((variables, objectives))
    columns = ["Index"] + [f"Var {i + 1}" for i in range(variables.shape[1])]
    columns += [f"Obj {i + 1}" for i in range(objectives.shape[1])]
    selected = set()
    order = np.arange(len(swarm))
    root = tk.Tk()
    root.title("IMOPSO · Select leaders")
    fig = Figure(figsize=(12, 6), constrained_layout=True)
    canvas = FigureCanvasTkAgg(fig, master=root)
    menu = ttk.Combobox(root, values=columns, state="readonly")
    menu.current(0)
    menu.pack()
    canvas.get_tk_widget().pack(fill="both", expand=True)
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 1]})
    images = []
    for ax, data, title in zip(axes, (variables, objectives), ("Variables", "Objectives")):
        image = ax.imshow(data, aspect="auto")
        images.append(image)
        fig.colorbar(image, ax=ax)
        ax.set_title(title)

    def refresh(event=None):
        col = menu.current()
        order[:] = np.argsort(values[:, col - 1], kind="stable") if col else np.arange(len(swarm))
        for ax, image, data in zip(axes, images, (variables, objectives)):
            image.set_data(data[order])
            ax.set_yticks(np.arange(len(order)))
            ax.set_yticklabels([f"✓ {i}" if i in selected else str(i) for i in order])
        canvas.draw()

    def click(event):
        if event.inaxes in axes and event.ydata is not None:
            row = int(round(event.ydata))
            if 0 <= row < len(order):
                selected.symmetric_difference_update([order[row]])
                refresh()

    def confirm():
        if selected:
            root.destroy()
        else:
            messagebox.showerror("Selection", "Choose at least one leader.", parent=root)

    menu.bind("<<ComboboxSelected>>", refresh)
    canvas.mpl_connect("button_press_event", click)
    tk.Button(root, text="Confirm selection", command=confirm).pack()
    refresh()
    root.mainloop()
    return [swarm[i] for i in sorted(selected)]
