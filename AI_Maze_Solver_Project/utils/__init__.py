"""
Utilities Package for Maze Generation and Visualization.
"""

from .maze_generator import (
    create_empty_grid,
    generate_random_obstacles,
    generate_recursive_backtracker_maze,
    generate_weighted_terrain_maze,
)
from .visualizer import render_maze_figure

__all__ = [
    "create_empty_grid",
    "generate_random_obstacles",
    "generate_recursive_backtracker_maze",
    "generate_weighted_terrain_maze",
    "render_maze_figure",
]
