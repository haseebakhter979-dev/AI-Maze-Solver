"""
Grid Renderer for Maze & Pathfinding Visualization.
- `render_maze_figure`: Interactive Plotly heatmap for static/step/completed inspection.
- `render_animation_frame_image`: Fast, high-contrast Matplotlib/Pillow RGB image for smooth
  live animation playback in Streamlit without WebGL/Plotly re-init black frames.
"""

from typing import Iterable, List, Optional, Set, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import plotly.graph_objects as go

Coord = Tuple[int, int]
Grid = List[List[int]]

# Semantic palette
COLOR_OPEN = "#F8FAFC"
COLOR_WALL = "#1E293B"
COLOR_WEIGHT = "#FDE68A"
COLOR_EXPLORED = "#93C5FD"
COLOR_FRONTIER = "#C4B5FD"
COLOR_PATH = "#F97316"
COLOR_START = "#10B981"
COLOR_GOAL = "#EF4444"
COLOR_GRID_BORDER = "#CBD5E1"


def _build_state_grid(
    grid: Grid,
    start: Coord,
    goal: Coord,
    explored: Optional[Iterable[Coord]] = None,
    frontier: Optional[Iterable[Coord]] = None,
    path: Optional[List[Coord]] = None,
) -> Tuple[List[List[str]], List[List[str]]]:
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    explored_set: Set[Coord] = set(explored) if explored else set()
    frontier_set: Set[Coord] = set(frontier) if frontier else set()
    path_set: Set[Coord] = set(path) if path else set()

    color_matrix = [[COLOR_OPEN for _ in range(cols)] for _ in range(rows)]
    hover_matrix = [["" for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            coord = (r, c)
            base_val = grid[r][c]

            if coord == start:
                col = COLOR_START
                label = f"({r}, {c}) — START"
            elif coord == goal:
                col = COLOR_GOAL
                label = f"({r}, {c}) — GOAL"
            elif coord in path_set:
                col = COLOR_PATH
                cost_str = "Cost: 5" if base_val == 2 else "Cost: 1"
                label = f"({r}, {c}) — FINAL PATH ({cost_str})"
            elif base_val == 1:
                col = COLOR_WALL
                label = f"({r}, {c}) — WALL (Blocked)"
            elif coord in frontier_set:
                col = COLOR_FRONTIER
                label = f"({r}, {c}) — FRONTIER"
            elif coord in explored_set:
                col = COLOR_EXPLORED
                label = f"({r}, {c}) — EXPLORED"
            elif base_val == 2:
                col = COLOR_WEIGHT
                label = f"({r}, {c}) — WEIGHTED CELL (Cost: 5)"
            else:
                col = COLOR_OPEN
                label = f"({r}, {c}) — OPEN CELL (Cost: 1)"

            color_matrix[r][c] = col
            hover_matrix[r][c] = label

    return color_matrix, hover_matrix


def render_animation_frame_image(
    grid: Grid,
    start: Coord,
    goal: Coord,
    explored: Optional[Iterable[Coord]] = None,
    frontier: Optional[Iterable[Coord]] = None,
    path: Optional[List[Coord]] = None,
    title: str = "Maze Animation",
) -> np.ndarray:
    """
    Renders a crisp RGB NumPy array frame using Matplotlib for flicker-free,
    black-screen-free live animation in Streamlit.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    path_set: Set[Coord] = set(path) if path else set()
    color_matrix, _ = _build_state_grid(grid, start, goal, explored, frontier, path)

    fig_size = 6.2
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), dpi=110)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor(COLOR_GRID_BORDER)

    for r in range(rows):
        for c in range(cols):
            rect = patches.Rectangle(
                (c, rows - 1 - r),
                1.0,
                1.0,
                facecolor=color_matrix[r][c],
                edgecolor=COLOR_GRID_BORDER,
                linewidth=0.7,
            )
            ax.add_patch(rect)

            if (r, c) == start:
                ax.text(
                    c + 0.5,
                    rows - 1 - r + 0.5,
                    "S",
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=max(7, min(13, int(180 / max(rows, cols, 1)))),
                    fontweight="bold",
                )
            elif (r, c) == goal:
                ax.text(
                    c + 0.5,
                    rows - 1 - r + 0.5,
                    "G",
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=max(7, min(13, int(180 / max(rows, cols, 1)))),
                    fontweight="bold",
                )
            elif grid[r][c] == 2 and (r, c) not in path_set:
                ax.text(
                    c + 0.5,
                    rows - 1 - r + 0.5,
                    "5",
                    color="#92400E",
                    ha="center",
                    va="center",
                    fontsize=max(6, min(10, int(140 / max(rows, cols, 1)))),
                    fontweight="bold",
                )

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", loc="left", pad=8)

    plt.tight_layout(pad=0.3)
    fig.canvas.draw()

    w, h = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb


def render_maze_figure(
    grid: Grid,
    start: Coord,
    goal: Coord,
    explored: Optional[Iterable[Coord]] = None,
    frontier: Optional[Iterable[Coord]] = None,
    path: Optional[List[Coord]] = None,
    title: str = "Maze Environment",
    height: int = 560,
) -> go.Figure:
    """
    Renders the 2D maze state-space as an interactive Plotly heatmap with hover details
    for static, step-by-step, and completed views.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    path_set: Set[Coord] = set(path) if path else set()
    color_matrix, hover_matrix = _build_state_grid(grid, start, goal, explored, frontier, path)

    unique_colors = [
        COLOR_OPEN,
        COLOR_WALL,
        COLOR_WEIGHT,
        COLOR_EXPLORED,
        COLOR_FRONTIER,
        COLOR_PATH,
        COLOR_START,
        COLOR_GOAL,
    ]
    color_to_idx = {col: idx for idx, col in enumerate(unique_colors)}

    z_matrix = [[color_to_idx[color_matrix[r][c]] for c in range(cols)] for r in range(rows)]

    n = len(unique_colors)
    discrete_colors = []
    for i, col in enumerate(unique_colors):
        low = i / n
        high = (i + 1) / n
        discrete_colors.append((low, col))
        discrete_colors.append((high, col))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            text=hover_matrix,
            hoverinfo="text",
            colorscale=discrete_colors,
            zmin=0,
            zmax=n,
            showscale=False,
            xgap=1.5,
            ygap=1.5,
        )
    )

    annotations = []
    font_size = max(9, min(16, int(300 / max(rows, cols, 1))))

    for r in range(rows):
        for c in range(cols):
            if (r, c) == start:
                annotations.append(
                    dict(
                        x=c, y=r, text="<b>S</b>", showarrow=False,
                        font=dict(color="white", size=font_size),
                    )
                )
            elif (r, c) == goal:
                annotations.append(
                    dict(
                        x=c, y=r, text="<b>G</b>", showarrow=False,
                        font=dict(color="white", size=font_size),
                    )
                )
            elif grid[r][c] == 2 and (r, c) not in path_set:
                annotations.append(
                    dict(
                        x=c, y=r, text="5", showarrow=False,
                        font=dict(color="#92400E", size=max(8, font_size - 2)),
                    )
                )

    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=16, color="#0F172A")),
        annotations=annotations,
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        plot_bgcolor=COLOR_GRID_BORDER,
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="linear",
            dtick=1 if cols <= 20 else 5,
            side="top",
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            autorange="reversed",
            tickmode="linear",
            dtick=1 if rows <= 20 else 5,
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    return fig
