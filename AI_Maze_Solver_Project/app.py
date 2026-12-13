"""
AI-Based Maze Solver & Pathfinding Visualizer
Course: Artificial Intelligence (BSAI-3D)
Submitted By:
  - Muhammad Ghulam Mouhiuddin (205)
  - Muhammad Haseeb Akhter (215)
  - Moiez Ali Khan (250)
Submitted To: Philemon Phlip
"""

import copy
import time
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from algorithms import ALGORITHMS
from algorithms.search_algorithms import HEURISTICS
from utils.maze_generator import (
    create_empty_grid,
    generate_random_obstacles,
    generate_recursive_backtracker_maze,
    generate_weighted_terrain_maze,
)
from utils.visualizer import render_animation_frame_image, render_maze_figure

# -----------------------------------------------------------------------------
# Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Maze Solver & Pathfinding Visualizer",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }
    .legend-box {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        background: #F1F5F9;
        padding: 10px 16px;
        border-radius: 8px;
        border: 1px solid #CBD5E1;
        margin-bottom: 12px;
        font-size: 0.88rem;
        color: #0F172A;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-weight: 500;
    }
    .swatch {
        width: 14px;
        height: 14px;
        border-radius: 3px;
        display: inline-block;
        border: 1px solid #64748B;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
def init_session_state() -> None:
    if "rows" not in st.session_state:
        st.session_state.rows = 15
    if "cols" not in st.session_state:
        st.session_state.cols = 15
    if "start" not in st.session_state:
        st.session_state.start = (0, 0)
    if "goal" not in st.session_state:
        st.session_state.goal = (14, 14)
    if "grid" not in st.session_state:
        st.session_state.grid = generate_recursive_backtracker_maze(
            15, 15, (0, 0), (14, 14), braid_prob=0.18, seed=42
        )
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "anim_step" not in st.session_state:
        st.session_state.anim_step = 0
    if "is_playing" not in st.session_state:
        st.session_state.is_playing = False
    if "comparison_results" not in st.session_state:
        st.session_state.comparison_results = []


init_session_state()


def reset_search_state() -> None:
    st.session_state.last_result = None
    st.session_state.anim_step = 0
    st.session_state.is_playing = False


def resize_grid(new_rows: int, new_cols: int) -> None:
    st.session_state.rows = new_rows
    st.session_state.cols = new_cols
    st.session_state.start = (0, 0)
    st.session_state.goal = (new_rows - 1, new_cols - 1)
    st.session_state.grid = generate_recursive_backtracker_maze(
        new_rows, new_cols, st.session_state.start, st.session_state.goal, braid_prob=0.18
    )
    st.session_state.comparison_results = []
    reset_search_state()


# -----------------------------------------------------------------------------
# Header Banner
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🧭 AI-Based Maze Solver & Pathfinding Visualizer</h1>
        <p>Interactive Demonstration &amp; Comparison of Uninformed and Informed State-Space Search Algorithms | BSAI-3D Semester Project</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Maze & Search Controls")

    # 1. Grid Dimensions
    st.subheader("1. Grid Configuration")
    col_r, col_c = st.columns(2)
    with col_r:
        new_rows = st.number_input("Rows", min_value=5, max_value=35, value=st.session_state.rows, step=1)
    with col_c:
        new_cols = st.number_input("Columns", min_value=5, max_value=35, value=st.session_state.cols, step=1)

    if (new_rows, new_cols) != (st.session_state.rows, st.session_state.cols):
        resize_grid(int(new_rows), int(new_cols))
        st.rerun()

    # 2. Start & Goal Coordinates
    st.subheader("2. Start & Goal Positions")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        sr = st.number_input("Start Row", 0, st.session_state.rows - 1, st.session_state.start[0])
    with s_col2:
        sc = st.number_input("Start Col", 0, st.session_state.cols - 1, st.session_state.start[1])

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        gr = st.number_input("Goal Row", 0, st.session_state.rows - 1, st.session_state.goal[0])
    with g_col2:
        gc = st.number_input("Goal Col", 0, st.session_state.cols - 1, st.session_state.goal[1])

    if (sr, sc) != st.session_state.start or (gr, gc) != st.session_state.goal:
        if (sr, sc) == (gr, gc):
            st.warning("Start and Goal cannot be the exact same cell.")
        else:
            st.session_state.start = (int(sr), int(sc))
            st.session_state.goal = (int(gr), int(gc))
            st.session_state.grid[int(sr)][int(sc)] = 0
            st.session_state.grid[int(gr)][int(gc)] = 0
            st.session_state.comparison_results = []
            reset_search_state()
            st.rerun()

    # 3. Maze Generation Presets
    st.subheader("3. Generate / Reset Maze")
    maze_type = st.selectbox(
        "Maze Pattern",
        [
            "Recursive Backtracker (Labyrinth)",
            "Random Obstacles (Uniform Cost)",
            "Weighted Terrain (Cost = 1 vs 5)",
            "Empty Open Grid",
        ],
    )
    density = st.slider("Obstacle Density", min_value=0.10, max_value=0.45, value=0.28, step=0.02)

    gen_col1, gen_col2 = st.columns(2)
    with gen_col1:
        if st.button("🎲 Generate Maze", use_container_width=True):
            r, c = st.session_state.rows, st.session_state.cols
            s, g = st.session_state.start, st.session_state.goal
            if maze_type == "Recursive Backtracker (Labyrinth)":
                st.session_state.grid = generate_recursive_backtracker_maze(r, c, s, g, braid_prob=0.18)
            elif maze_type == "Random Obstacles (Uniform Cost)":
                st.session_state.grid = generate_random_obstacles(r, c, s, g, wall_density=density)
            elif maze_type == "Weighted Terrain (Cost = 1 vs 5)":
                st.session_state.grid = generate_weighted_terrain_maze(r, c, s, g, wall_density=density * 0.75, weight_density=0.22)
            else:
                st.session_state.grid = create_empty_grid(r, c)
            st.session_state.comparison_results = []
            reset_search_state()
            st.rerun()

    with gen_col2:
        if st.button("🧹 Clear Grid", use_container_width=True):
            st.session_state.grid = create_empty_grid(st.session_state.rows, st.session_state.cols)
            st.session_state.comparison_results = []
            reset_search_state()
            st.rerun()

    # 4. Algorithm & Heuristic Selection
    st.subheader("4. Search Strategy")
    selected_algo = st.selectbox("Select Search Algorithm", list(ALGORITHMS.keys()))

    is_informed = selected_algo in ("Greedy Best-First Search", "A* Search")
    selected_heuristic_name = st.selectbox(
        "Heuristic Function h(n)",
        list(HEURISTICS.keys()),
        disabled=not is_informed,
        help="Used by Informed Search algorithms (Greedy Best-First & A*).",
    )
    heuristic_fn = HEURISTICS[selected_heuristic_name]

    anim_speed = st.slider(
        "Animation Delay (sec/step)",
        min_value=0.005,
        max_value=0.25,
        value=0.03,
        step=0.005,
        format="%.3f",
    )

    st.divider()
    st.caption(
        "**Group Members (BSAI-3D):**\n"
        "- Muhammad Ghulam Mouhiuddin (205)\n"
        "- Muhammad Haseeb Akhter (215)\n"
        "- Moiez Ali Khan (250)\n\n"
        "**Submitted To:** Philemon Phlip"
    )

# -----------------------------------------------------------------------------
# Main Workspace Tabs
# -----------------------------------------------------------------------------
tab_solver, tab_editor, tab_compare, tab_theory = st.tabs(
    [
        "🔍 Interactive Visualizer",
        "🧱 Manual Maze Builder",
        "📊 Algorithm Comparison Benchmark",
        "📘 AI Search Theory & Formulation",
    ]
)

# =============================================================================
# TAB 1: INTERACTIVE VISUALIZER
# =============================================================================
with tab_solver:
    # Color Legend
    st.markdown(
        """
        <div class="legend-box">
            <span class="legend-item"><span class="swatch" style="background:#10B981;"></span> Start (S)</span>
            <span class="legend-item"><span class="swatch" style="background:#EF4444;"></span> Goal (G)</span>
            <span class="legend-item"><span class="swatch" style="background:#F8FAFC;"></span> Open Cell (Cost 1)</span>
            <span class="legend-item"><span class="swatch" style="background:#1E293B;"></span> Wall (Blocked)</span>
            <span class="legend-item"><span class="swatch" style="background:#FDE68A;"></span> Weighted Cell (Cost 5)</span>
            <span class="legend-item"><span class="swatch" style="background:#93C5FD;"></span> Explored / Visited</span>
            <span class="legend-item"><span class="swatch" style="background:#C4B5FD;"></span> Frontier</span>
            <span class="legend-item"><span class="swatch" style="background:#F97316;"></span> Final Solution Path</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Playback Control Bar: Run, Pause, Step, Reset
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.2, 1.0, 1.0, 1.0, 1.3])

    with ctrl1:
        if st.button("▶️ Run / Play", type="primary", use_container_width=True):
            # Execute algorithm if not yet computed or if user wants fresh playback from start
            if st.session_state.last_result is None or st.session_state.last_result["algorithm"] != selected_algo:
                algo_fn = ALGORITHMS[selected_algo]
                st.session_state.last_result = algo_fn(
                    st.session_state.grid, st.session_state.start, st.session_state.goal, heuristic_fn
                )
                st.session_state.anim_step = 0
            elif st.session_state.anim_step >= len(st.session_state.last_result["explored_order"]):
                st.session_state.anim_step = 0
            st.session_state.is_playing = True

    with ctrl2:
        if st.button("⏸️ Pause", use_container_width=True):
            st.session_state.is_playing = False

    with ctrl3:
        if st.button("⏭️ Step +1", use_container_width=True):
            if st.session_state.last_result is None or st.session_state.last_result["algorithm"] != selected_algo:
                algo_fn = ALGORITHMS[selected_algo]
                st.session_state.last_result = algo_fn(
                    st.session_state.grid, st.session_state.start, st.session_state.goal, heuristic_fn
                )
                st.session_state.anim_step = 1
            else:
                max_steps = len(st.session_state.last_result["explored_order"])
                st.session_state.anim_step = min(max_steps, st.session_state.anim_step + 1)
            st.session_state.is_playing = False

    with ctrl4:
        if st.button("⚡ Instant Solve", use_container_width=True):
            algo_fn = ALGORITHMS[selected_algo]
            res = algo_fn(st.session_state.grid, st.session_state.start, st.session_state.goal, heuristic_fn)
            st.session_state.last_result = res
            st.session_state.anim_step = len(res["explored_order"])
            st.session_state.is_playing = False

    with ctrl5:
        if st.button("🔄 Reset Search", use_container_width=True):
            reset_search_state()
            st.rerun()

    # Determine current animation frame state
    res = st.session_state.last_result
    if res is not None and res["algorithm"] != selected_algo:
        # Algorithm dropdown changed after previous run
        reset_search_state()
        res = None

    grid_col, stats_col = st.columns([2.2, 1.0])

    with grid_col:
        chart_placeholder = st.empty()

    with stats_col:
        st.subheader("📈 Run Metrics")
        status_placeholder = st.empty()
        m1, m2 = st.columns(2)
        metric_path = m1.empty()
        metric_cost = m2.empty()
        m3, m4 = st.columns(2)
        metric_explored = m3.empty()
        metric_time = m4.empty()
        progress_placeholder = st.empty()

    def draw_current_frame(step_idx: int, animate_mode: bool = False) -> None:
        if res is None:
            fig = render_maze_figure(
                st.session_state.grid,
                st.session_state.start,
                st.session_state.goal,
                title=f"Ready — Selected Algorithm: {selected_algo}",
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True, key="maze_idle_view")
            status_placeholder.info("Click **▶️ Run / Play** to animate exploration or **⚡ Instant Solve**.")
            metric_path.metric("Path Length (Steps)", "—")
            metric_cost.metric("Total Path Cost", "—")
            metric_explored.metric("Explored Cells", "0")
            metric_time.metric("Execution Time", "—")
            return

        total_explored = len(res["explored_order"])
        clamped_step = max(0, min(step_idx, total_explored))
        current_explored = res["explored_order"][:clamped_step]
        current_frontier = (
            res["frontier_snapshots"][clamped_step - 1]
            if clamped_step > 0 and clamped_step - 1 < len(res["frontier_snapshots"])
            else []
        )
        is_finished = clamped_step >= total_explored
        current_path = res["path"] if (is_finished and res["found"]) else []
        frame_title = f"{res['algorithm']} — Step {clamped_step} / {total_explored}"

        if animate_mode and not is_finished:
            rgb_frame = render_animation_frame_image(
                st.session_state.grid,
                st.session_state.start,
                st.session_state.goal,
                explored=current_explored,
                frontier=current_frontier,
                path=[],
                title=frame_title,
            )
            chart_placeholder.image(rgb_frame, use_container_width=True)
        else:
            fig = render_maze_figure(
                st.session_state.grid,
                st.session_state.start,
                st.session_state.goal,
                explored=current_explored,
                frontier=current_frontier if not is_finished else [],
                path=current_path,
                title=frame_title,
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"maze_state_{clamped_step}_{is_finished}")

        if not is_finished:
            status_placeholder.warning(f"Exploring state space... ({clamped_step}/{total_explored} nodes)")
            progress_placeholder.progress(clamped_step / max(1, total_explored))
            metric_path.metric("Path Length (Steps)", "...")
            metric_cost.metric("Total Path Cost", "...")
            metric_explored.metric("Explored Cells", f"{clamped_step} / {total_explored}")
            metric_time.metric("Execution Time", f"{res['execution_time_ms']:.3f} ms")
        else:
            progress_placeholder.progress(1.0)
            if res["found"]:
                status_placeholder.success(f"✅ Goal Reached using **{res['algorithm']}**!")
                metric_path.metric("Path Length (Steps)", f"{res['path_length']}")
                metric_cost.metric("Total Path Cost", f"{res['total_cost']}")
            else:
                status_placeholder.error("❌ No Solution Found — Goal is unreachable!")
                metric_path.metric("Path Length (Steps)", "N/A")
                metric_cost.metric("Total Path Cost", "N/A")
            metric_explored.metric("Explored Cells", f"{res['explored_count']}")
            metric_time.metric("Execution Time", f"{res['execution_time_ms']:.3f} ms")

    # Animation loop when playing
    if res is not None and st.session_state.is_playing:
        total_steps = len(res["explored_order"])
        batch_size = max(1, total_steps // 90)
        while st.session_state.is_playing and st.session_state.anim_step < total_steps:
            st.session_state.anim_step = min(total_steps, st.session_state.anim_step + batch_size)
            is_done = st.session_state.anim_step >= total_steps
            if not is_done:
                status_placeholder.warning(f"Exploring state space... ({st.session_state.anim_step}/{total_steps} nodes)")
                progress_placeholder.progress(st.session_state.anim_step / max(1, total_steps))
                metric_path.metric("Path Length (Steps)", "...")
                metric_cost.metric("Total Path Cost", "...")
                metric_explored.metric("Explored Cells", f"{st.session_state.anim_step} / {total_steps}")
                metric_time.metric("Execution Time", f"{res['execution_time_ms']:.3f} ms")
                draw_current_frame(st.session_state.anim_step, animate_mode=True)
                time.sleep(anim_speed)
        st.session_state.is_playing = False
        st.session_state.anim_step = total_steps
        draw_current_frame(total_steps, animate_mode=False)
    else:
        draw_current_frame(st.session_state.anim_step, animate_mode=False)


# =============================================================================
# TAB 2: MANUAL MAZE BUILDER
# =============================================================================
with tab_editor:
    st.subheader("🧱 Interactive Manual Maze Editor")
    st.write(
        "Edit cells directly in the interactive grid table below or toggle individual coordinates. "
        "**Cell Values:** `0` = Open Cell (Cost 1), `1` = Wall / Obstacle, `2` = Weighted Cell (Cost 5)."
    )

    ed_col1, ed_col2 = st.columns([1.4, 1.0])

    with ed_col1:
        grid_df = pd.DataFrame(
            st.session_state.grid,
            columns=[f"C{c}" for c in range(st.session_state.cols)],
            index=[f"R{r}" for r in range(st.session_state.rows)],
        )
        edited_df = st.data_editor(
            grid_df,
            use_container_width=True,
            height=420,
            key="maze_data_editor",
        )

        btn_apply, btn_invert = st.columns(2)
        with btn_apply:
            if st.button("💾 Apply Grid Changes", type="primary", use_container_width=True):
                raw_vals = edited_df.fillna(0).astype(int).values.tolist()
                # Clamp values to valid codes {0, 1, 2} and ensure Start/Goal remain open
                cleaned = [
                    [val if val in (0, 1, 2) else 0 for val in row]
                    for row in raw_vals
                ]
                sr, sc = st.session_state.start
                gr, gc = st.session_state.goal
                cleaned[sr][sc] = 0
                cleaned[gr][gc] = 0
                st.session_state.grid = cleaned
                st.session_state.comparison_results = []
                reset_search_state()
                st.success("Manual maze updates saved!")
                st.rerun()

        with btn_invert:
            st.caption("Tip: Click any cell in the table, type `0`, `1`, or `2`, and click **Apply Grid Changes**.")

    with ed_col2:
        st.markdown("**Quick Single-Cell Toggle**")
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            t_row = st.number_input("Row", 0, st.session_state.rows - 1, 0, key="toggle_r")
        with tc2:
            t_col = st.number_input("Col", 0, st.session_state.cols - 1, 1, key="toggle_c")
        with tc3:
            t_type = st.selectbox("Type", ["0: Open", "1: Wall", "2: Weight (5)"])

        if st.button("Set Cell Value", use_container_width=True):
            coord = (int(t_row), int(t_col))
            if coord in (st.session_state.start, st.session_state.goal):
                st.error("Cannot place a wall or weight on Start or Goal.")
            else:
                st.session_state.grid[coord[0]][coord[1]] = int(t_type.split(":")[0])
                st.session_state.comparison_results = []
                reset_search_state()
                st.rerun()

        preview_fig = render_maze_figure(
            st.session_state.grid,
            st.session_state.start,
            st.session_state.goal,
            title="Current Maze Preview",
            height=340,
        )
        st.plotly_chart(preview_fig, use_container_width=True, key="editor_preview")


# =============================================================================
# TAB 3: ALGORITHM COMPARISON BENCHMARK
# =============================================================================
with tab_compare:
    st.subheader("📊 Head-to-Head Algorithm Comparison on Current Maze")
    st.write(
        "Run all five search algorithms simultaneously on the exact same maze to compare "
        "**Solution Status**, **Path Length**, **Total Path Cost**, **Explored Cells**, and **Execution Time (ms)**."
    )

    if st.button("🚀 Run All 5 Algorithms & Compare", type="primary"):
        benchmark_rows = []
        algo_outputs: Dict[str, Dict] = {}

        for name, fn in ALGORITHMS.items():
            # Run 5 warm iterations for stable microsecond-level timing, keep first trace for visualization
            first_run = fn(st.session_state.grid, st.session_state.start, st.session_state.goal, heuristic_fn)
            timings = [first_run["execution_time_ms"]]
            for _ in range(4):
                repeat_run = fn(st.session_state.grid, st.session_state.start, st.session_state.goal, heuristic_fn)
                timings.append(repeat_run["execution_time_ms"])

            avg_time = round(sum(timings) / len(timings), 4)
            first_run["execution_time_ms"] = avg_time
            algo_outputs[name] = first_run

            category = "Informed (Heuristic)" if name in ("Greedy Best-First Search", "A* Search") else "Uninformed (Blind)"
            benchmark_rows.append(
                {
                    "Algorithm": name,
                    "Category": category,
                    "Solution Found": "Yes" if first_run["found"] else "No",
                    "Path Length (Steps)": first_run["path_length"] if first_run["found"] else None,
                    "Total Path Cost": first_run["total_cost"] if first_run["found"] else None,
                    "Explored Cells": first_run["explored_count"],
                    "Avg Execution Time (ms)": avg_time,
                }
            )

        st.session_state.comparison_results = benchmark_rows
        st.session_state.benchmark_outputs = algo_outputs

    if st.session_state.comparison_results:
        df_bench = pd.DataFrame(st.session_state.comparison_results)
        st.dataframe(
            df_bench,
            use_container_width=True,
            hide_index=True,
        )

        # Bar charts comparing Explored Cells & Path Length
        c1, c2 = st.columns(2)
        with c1:
            fig_explored = px.bar(
                df_bench,
                x="Algorithm",
                y="Explored Cells",
                color="Category",
                text="Explored Cells",
                title="Nodes Explored (Lower = More Search Efficient)",
                color_discrete_map={
                    "Uninformed (Blind)": "#3B82F6",
                    "Informed (Heuristic)": "#10B981",
                },
            )
            fig_explored.update_traces(textposition="outside")
            fig_explored.update_layout(xaxis_title="", yaxis_title="Explored Cells", height=380)
            st.plotly_chart(fig_explored, use_container_width=True)

        with c2:
            valid_paths = df_bench.dropna(subset=["Path Length (Steps)"])
            if not valid_paths.empty:
                fig_path = px.bar(
                    valid_paths,
                    x="Algorithm",
                    y="Total Path Cost",
                    color="Category",
                    text="Total Path Cost",
                    title="Total Path Cost (Lower = More Optimal Route)",
                    color_discrete_map={
                        "Uninformed (Blind)": "#6366F1",
                        "Informed (Heuristic)": "#F59E0B",
                    },
                )
                fig_path.update_traces(textposition="outside")
                fig_path.update_layout(xaxis_title="", yaxis_title="Total Path Cost", height=380)
                st.plotly_chart(fig_path, use_container_width=True)
            else:
                st.warning("No path exists in the current maze; modify walls and re-run benchmark.")

        # Side-by-side mini visual comparison of all 5 algorithms
        if "benchmark_outputs" in st.session_state:
            st.markdown("### Side-by-Side Exploration & Path Comparison")
            cols_top = st.columns(3)
            cols_bot = st.columns(2)
            all_cols = cols_top + cols_bot
            for idx, (algo_name, out) in enumerate(st.session_state.benchmark_outputs.items()):
                with all_cols[idx]:
                    mini_fig = render_maze_figure(
                        st.session_state.grid,
                        st.session_state.start,
                        st.session_state.goal,
                        explored=out["explored_order"],
                        path=out["path"],
                        title=f"{algo_name.split(' (')[0]} | Steps: {out['path_length']} | Explored: {out['explored_count']}",
                        height=300,
                    )
                    st.plotly_chart(mini_fig, use_container_width=True, key=f"mini_cmp_{idx}")


# =============================================================================
# TAB 4: AI SEARCH THEORY & STATE-SPACE FORMULATION
# =============================================================================
with tab_theory:
    st.subheader("📘 State-Space Search Formulation & Algorithm Properties")
    st.markdown(
        """
        ### 1. Problem Formulation as State-Space Search
        - **State Space ($S$):** All walkable cells $(r, c)$ in the $R \times C$ two-dimensional grid.
        - **Initial State ($s_0$):** The designated Start coordinate $(r_{\text{start}}, c_{\text{start}})$.
        - **Actions ($A(s)$):** Four-directional movement: `UP (-1, 0)`, `DOWN (+1, 0)`, `LEFT (0, -1)`, `RIGHT (0, +1)` into non-wall cells.
        - **Transition Model ($T(s, a)$):** Deterministic movement to the adjacent grid cell $s'$.
        - **Goal Test:** Checks whether current state $s == s_{\text{goal}}$.
        - **Step Cost ($c(s, a, s')$):** Uniform cost of `1` per move on standard grids (and `5` for optional weighted cells).

        ### 2. Theoretical Comparison of Implemented Algorithms
        | Algorithm | Type | Data Structure | Evaluation Function | Complete? | Optimal? |
        | :--- | :--- | :--- | :--- | :---: | :---: |
        | **Breadth-First Search (BFS)** | Uninformed | FIFO Queue | Depth $d(n)$ | Yes | Yes (unit costs) |
        | **Depth-First Search (DFS)** | Uninformed | LIFO Stack | Depth-first | Yes (finite graph) | No |
        | **Uniform-Cost Search (UCS)** | Uninformed | Min-Priority Queue | $g(n)$ | Yes | Yes |
        | **Greedy Best-First Search** | Informed | Min-Priority Queue | $h(n)$ | Yes (graph search) | No |
        | **A\* Search** | Informed | Min-Priority Queue | $f(n) = g(n) + h(n)$ | Yes | Yes (admissible $h$) |

        ### 3. Heuristic Functions
        - **Manhattan Distance ($L_1$ norm):** $h(n) = |r_n - r_{\text{goal}}| + |c_n - c_{\text{goal}}|$. Exact shortest distance when no obstacles exist on a 4-connected grid; strictly admissible and consistent.
        - **Euclidean Distance ($L_2$ norm):** $h(n) = \sqrt{(r_n - r_{\text{goal}})^2 + (c_n - c_{\text{goal}})^2}$. Admissible since straight-line distance never overestimates 4-directional grid steps.
        """
    )
