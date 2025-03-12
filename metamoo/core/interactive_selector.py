#!/usr/bin/env python
# Created by "Thieu" at 16:29, 11/03/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import messagebox, ttk
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, leaves_list
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


selected_solutions = []  # Danh sách solutions được chọn
previous_selected_indices = []  # Solutions được chọn từ vòng trước
current_sort_column = "None"  # Cột được chọn để sort
colorbar_vars, colorbar_objs = None, None  # Lưu colorbars của hai heatmaps


def hierarchical_clustering(df):
    """Thực hiện hierarchical clustering để nhóm solutions gần nhau"""
    distance_matrix = pdist(df.to_numpy(), metric="euclidean")
    linkage_matrix = linkage(distance_matrix, method="ward")
    ordered_indices = leaves_list(linkage_matrix)
    return df.iloc[ordered_indices]


def select_leaders_by_human_interaction(swarm):
    """Tkinter GUI với click event và đồng bộ solution index khi sort"""
    global selected_solutions, previous_selected_indices, current_sort_column
    global colorbar_vars, colorbar_objs
    selected_solutions = []

    # Convert swarm data to DataFrame
    swarm_positions = np.array([p.solution for p in swarm])
    swarm_objs = np.array([p.objectives for p in swarm])

    # **Tạo 2 DataFrames riêng biệt**
    df_vars = pd.DataFrame(swarm_positions, columns=[f"Var {i}" for i in range(swarm_positions.shape[1])])
    df_objs = pd.DataFrame(swarm_objs, columns=[f"Obj {j}" for j in range(swarm_objs.shape[1])])

    # Cột "Selected" để hiển thị solutions được chọn
    selected_column = np.zeros(len(df_vars))
    for idx in previous_selected_indices:
        selected_column[idx] = 0.5
    df_vars.insert(0, "Selected", selected_column)
    df_objs.insert(0, "Selected", selected_column)

    # Cột Index để hiển thị số thứ tự solution (Gốc)
    df_vars.insert(1, "Index", range(len(df_vars)))
    df_objs.insert(1, "Index", range(len(df_objs)))

    # **Sort theo cột được chọn**
    if current_sort_column in df_vars.columns:
        df_vars = df_vars.sort_values(by=[current_sort_column])
        df_objs = df_objs.set_index(df_objs["Index"]).loc[df_vars["Index"]].reset_index(drop=True)
    elif current_sort_column in df_objs.columns:
        df_objs = df_objs.sort_values(by=[current_sort_column])
        df_vars = df_vars.set_index(df_vars["Index"]).loc[df_objs["Index"]].reset_index(drop=True)

    # **Cập nhật lại trục Oy**
    y_labels = df_vars["Index"].astype(str).to_list()

    # **Tạo Figure cho heatmaps**
    fig, (ax_selected, ax_vars, ax_objs) = plt.subplots(1, 3, figsize=(15, 6),
                                                        gridspec_kw={'width_ratios': [1, 7, 2]})

    # **Tạo Tkinter main window**
    root = tk.Tk()
    root.title("IMOPSO Solution Selection")
    root.geometry("1200x800")

    # **Tạo Frames cho layout cố định**
    frame_left = tk.Frame(root, width=150, height=800)
    frame_middle = tk.Frame(root, width=800, height=800)
    frame_right = tk.Frame(root, width=250, height=800)

    frame_left.pack(side="left", fill="both", expand=False)
    frame_middle.pack(side="left", fill="both", expand=True)
    frame_right.pack(side="left", fill="both", expand=False)

    # Function để chọn solutions khi click
    def on_click(event):
        print(event)
        """Cho phép người dùng click vào cell của heatmap để chọn solution"""
        global selected_solutions
        if event.inaxes in [ax_vars, ax_objs]:
            row_index = int(round(event.ydata))
            if 0 <= row_index < len(swarm):
                real_index = df_vars.index[row_index]  # Lấy index thực của solution được chọn

                if real_index in selected_solutions:
                    selected_solutions.remove(real_index)
                else:
                    selected_solutions.append(real_index)

                # Cập nhật cột Selected
                df_vars.iloc[:, 0] = 0
                df_objs.iloc[:, 0] = 0
                for idx in selected_solutions:
                    df_vars.loc[idx, "Selected"] = 1
                    df_objs.loc[idx, "Selected"] = 1

                update_heatmap()

    # Function để cập nhật heatmaps khi chọn solutions
    def update_heatmap():
        """ Refresh heatmaps khi có sự thay đổi lựa chọn mà không làm mất colorbar """
        global colorbar_vars, colorbar_objs
        ax_vars.clear()
        ax_objs.clear()
        ax_selected.clear()

        # **Vẽ lại heatmap Decision Variables**
        cax_vars = ax_vars.matshow(df_vars.iloc[:, 2:].to_numpy(), cmap="viridis", aspect="auto")

        # **Fix: Xóa colorbar cũ trước khi tạo lại**
        if colorbar_vars is not None and colorbar_vars.ax in fig.axes:
            colorbar_objs = None

            # **Fix: Luôn tạo lại colorbar mới**
        colorbar_vars = fig.colorbar(cax_vars, ax=ax_vars, fraction=0.05, pad=0.05)
        colorbar_vars.ax.set_position([0.66, 0.1, 0.02, 0.8])  # Cố định vị trí

        # **Vẽ lại heatmap Objective Values**
        cax_objs = ax_objs.matshow(df_objs.iloc[:, 2:].to_numpy(), cmap="plasma", aspect="auto")

        # **Fix: Xóa colorbar cũ trước khi tạo lại**
        if colorbar_objs is not None and colorbar_objs.ax in fig.axes:
            colorbar_objs = None

            # **Fix: Luôn tạo lại colorbar mới**
        colorbar_objs = fig.colorbar(cax_objs, ax=ax_objs, fraction=0.05, pad=0.05)
        colorbar_objs.ax.set_position([0.95, 0.1, 0.02, 0.8])  # Cố định vị trí

        # **Vẽ cột Selected**
        ax_selected.matshow(df_vars.iloc[:, [0]].to_numpy(), cmap=ListedColormap(["white", "yellow"]), aspect="auto")

        # **Cập nhật trục Oy với thứ tự index mới**
        ax_selected.set_yticks(range(len(df_vars)))
        ax_selected.set_yticklabels(y_labels)

        ax_vars.set_yticks(range(len(df_vars)))
        ax_vars.set_yticklabels(y_labels)

        ax_objs.set_yticks(range(len(df_objs)))
        ax_objs.set_yticklabels(y_labels)

        ax_selected.set_title("Selected Index")
        ax_vars.set_title("Decision Variables")
        ax_objs.set_title("Objective Values")

        # **Fix: Giữ nguyên kích thước heatmap**
        ax_selected.set_position([0.05, 0.1, 0.1, 0.8])
        ax_vars.set_position([0.2, 0.1, 0.45, 0.8])  # Giữ tỷ lệ hợp lý
        ax_objs.set_position([0.74, 0.1, 0.2, 0.8])  # Giữ tỷ lệ hợp lý

        fig.canvas.draw()

    update_heatmap()

    # Nhúng Figure vào Tkinter Frames
    canvas = FigureCanvasTkAgg(fig, master=frame_middle)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    # **Gán sự kiện click**
    fig.canvas.mpl_connect("button_press_event", on_click)

    # **Dropdown để chọn cột sort**
    sort_options = ["None"] + list(df_vars.columns[2:]) + list(df_objs.columns[2:])
    sort_var = tk.StringVar(root)
    sort_var.set(current_sort_column)

    def update_sort(*args):
        """Cập nhật sort khi chọn"""
        global current_sort_column
        current_sort_column = sort_var.get()
        root.destroy()
        select_leaders_by_human_interaction(swarm)

    tk.Label(frame_left, text="Sort by Column").pack(pady=5)
    sort_dropdown = ttk.Combobox(frame_left, textvariable=sort_var, values=sort_options, state="readonly")
    sort_dropdown.pack(pady=5)
    sort_dropdown.bind("<<ComboboxSelected>>", update_sort)

    # **Nút xác nhận lựa chọn**
    def confirm_selection():
        global previous_selected_indices
        if len(selected_solutions) == 0:
            messagebox.showerror("Error", "You must select at least one solution!")
            return

        previous_selected_indices = selected_solutions[:]
        root.destroy()

    tk.Button(frame_left, text="Confirm Selection", command=confirm_selection).pack(pady=5)

    root.mainloop()

    if len(selected_solutions) == 0:
        return select_leaders_by_human_interaction(swarm)

    return [swarm[idx] for idx in selected_solutions]
