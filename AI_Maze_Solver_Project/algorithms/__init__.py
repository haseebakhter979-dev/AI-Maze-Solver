"""
Search Algorithms Package for AI-Based Maze Solver & Pathfinding Visualizer.
"""

from .search_algorithms import (
    bfs,
    dfs,
    ucs,
    greedy_best_first,
    astar,
    ALGORITHMS,
)

__all__ = [
    "bfs",
    "dfs",
    "ucs",
    "greedy_best_first",
    "astar",
    "ALGORITHMS",
]
